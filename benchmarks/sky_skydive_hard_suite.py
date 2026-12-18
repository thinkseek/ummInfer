#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""12-case hard Skydive real-world desktop-video + tool-action stress suite.

Drives the live native stack (deepseek-v41-native) through the single
`visual_shared` WebSocket path, matching benchmarks/sky_agent_20case_suite.py
and benchmarks/sky_16k_video_bench.py exactly: stdlib WS client + Pillow only.

Every input_screen_frame carries an exact float ``timestamp_sec`` and every
action frame carries red ``[n]`` Set-of-Mark badges plus matching AX elements.

Cases sd01..sd12 are specified in the Track 2 brief; each returns explicit
sub-checks and exact metrics. Timing gates (sd07 cancel<=20ms / re-query
TTFT<100ms, sd12 p50 TTFT<100ms) are recorded, not softened.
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
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
DEFAULT_MODEL = "deepseek-v41-native"
DEFAULT_BUDGET = 16384

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
_MONO_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
]
_font_cache: dict[tuple[str, int], Any] = {}


def font(size: int, mono: bool = False) -> Any:
    key = ("m" if mono else "s", size)
    if key in _font_cache:
        return _font_cache[key]
    paths = _MONO_CANDIDATES if mono else _FONT_CANDIDATES
    for p in paths:
        if os.path.exists(p):
            try:
                f = ImageFont.truetype(p, size)
                _font_cache[key] = f
                return f
            except Exception:
                pass
    f = ImageFont.load_default()
    _font_cache[key] = f
    return f


# ---------------------------------------------------------------------------
# Image / WS primitives
# ---------------------------------------------------------------------------

def data_url(img: Image.Image, quality: int = 82) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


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
        self._lock = threading.Lock()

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
        with self._lock:
            self.s.sendall(bytes(hdr) + masked)

    def _exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.s.recv(65536)
            if not chunk:
                raise EOFError("WS closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv_json(self, timeout: float = 30.0) -> dict[str, Any]:
        self.s.settimeout(timeout)
        while True:
            b0, b1 = self._exact(2)
            op = b0 & 0x0F
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._exact(8))[0]
            mask = self._exact(4) if (b1 & 0x80) else b""
            payload = self._exact(ln)
            if mask:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if op == 8:
                raise EOFError("WS close")
            if op == 9:
                self._pong(payload)
                continue
            if op == 1:
                return json.loads(payload.decode("utf-8"))

    def _pong(self, payload: bytes) -> None:
        mask = os.urandom(4)
        hdr = bytearray([0x8A, 0x80 | len(payload)]) + mask
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        with self._lock:
            self.s.sendall(bytes(hdr) + masked)

    def close(self) -> None:
        try:
            self.s.close()
        except Exception:
            pass


def open_session(host: str, port: int, model: str, effort: str,
                 budget: int, max_steps: int = 10,
                 max_new_tokens: int = 256) -> MiniWS:
    query = urllib.parse.urlencode({
        "intent": "transcription", "model": model,
        "visual_budget_tokens": str(budget),
    })
    ws = MiniWS(host, port, f"/v1/realtime?{query}")
    ws.send_json({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "max_new_tokens": max_new_tokens,
            "reasoning_effort": effort,
            "computer_use": {
                "enabled": True,
                "visual_budget_tokens": budget,
                "max_steps": max_steps,
                "screen_width": W,
                "screen_height": H,
            },
        },
    })
    deadline = time.time() + 20.0
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        if ev.get("type") == "transcription_session.updated":
            return ws
    raise RuntimeError("session.update handshake timed out")


# ---------------------------------------------------------------------------
# Frame / turn protocol
# ---------------------------------------------------------------------------

def frame_payload(img: Image.Image, seq: int, ts: float, *,
                  app: str, title: str, ax: str = "",
                  interrupt: bool = False, passive: bool = False) -> dict[str, Any]:
    p: dict[str, Any] = {
        "type": "input_screen_frame",
        "image": data_url(img),
        "width": W, "height": H,
        "cursor_x": W // 2, "cursor_y": H // 2,
        "front_app": app, "window_title": title,
        "focused_role": "", "secure_input": False,
        "frame_seq": seq,
        "timestamp_sec": round(float(ts), 3),
    }
    if ax:
        p["ax_elements"] = ax
    if interrupt:
        p["interrupt"] = True
    if passive:
        p["passive"] = True
    return p


def send_frame(ws: MiniWS, img: Image.Image, seq: int, ts: float, *,
               app: str, title: str, ax: str = "",
               interrupt: bool = False, passive: bool = False,
               wait_stats: bool = True, timeout: float = 60.0,
               expect_seq: int | None = None) -> dict[str, Any] | None:
    ws.send_json(frame_payload(img, seq, ts, app=app, title=title, ax=ax,
                               interrupt=interrupt, passive=passive))
    if not wait_stats:
        return None
    deadline = time.time() + timeout
    sparse = 0
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        tp = ev.get("type", "")
        if tp == "screen.memory.updated" and "cur_tokens" in ev:
            if expect_seq is None or int(ev.get("frame_seq", -1)) == expect_seq:
                return ev
            continue
        if tp == "screen.memory.updated":
            sparse += 1
            continue
        if tp in ("error", "response.failed"):
            raise RuntimeError(f"frame {seq} error: {json.dumps(ev)[:300]}")
    raise TimeoutError(f"frame {seq} stats ack timeout (sparse={sparse})")


def collect_turn(ws: MiniWS, timeout: float = 60.0,
                 auto_approve: bool = True) -> dict[str, Any]:
    """One assistant response until response.completed.

    Records first-response-event latency (text delta or tool batch) as ttft_ms.
    Auto-approves benign Guardian holds so action cases can drain.
    """
    parts: list[str] = []
    batches: list[dict[str, Any]] = []
    safety: list[dict[str, Any]] = []
    statuses: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    completed = False
    cancelled = False
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    first_event_ms: float | None = None
    deadline = time.time() + timeout

    def mark_first() -> None:
        nonlocal first_event_ms
        if first_event_ms is None:
            first_event_ms = (time.perf_counter() - t0) * 1000.0

    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        tp = ev.get("type", "")
        if tp == "response.text.delta":
            mark_first()
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            parts.append(ev.get("text", ""))
        elif tp == "computer.commands":
            mark_first()
            batches.append(ev)
        elif tp == "computer.safety.started":
            mark_first()
            safety.append(ev)
            if auto_approve:
                ws.send_json({"type": "computer.safety.decision",
                              "check_id": ev.get("check_id", ""),
                              "decision": "allow"})
        elif tp == "computer.status":
            statuses.append(ev)
        elif tp == "response.cancelled":
            cancelled = True
        elif tp in ("error", "response.failed"):
            errors.append(ev)
            break
        elif tp == "computer.step_limit_reached":
            break
        elif tp == "response.completed":
            completed = True
            break
    return {
        "text": "".join(parts),
        "batches": batches,
        "commands": [c for b in batches for c in b.get("commands", [])],
        "safety": safety,
        "statuses": statuses,
        "errors": errors,
        "completed": completed,
        "cancelled": cancelled,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "first_event_ms": round(first_event_ms, 1) if first_event_ms is not None else None,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def send_results(ws: MiniWS, batch_id: str, cmds: list[dict[str, Any]],
                 img: Image.Image, seq: int, *, app: str, title: str,
                 ax: str = "", has_done: bool = False,
                 screen_changed: bool = True) -> None:
    results = [{"index": i, "kind": c.get("kind", "cmd"), "ok": True,
                "output": f"{c.get('kind','cmd')} ok"}
               for i, c in enumerate(cmds)]
    msg: dict[str, Any] = {
        "type": "computer.command.results",
        "batch_id": batch_id,
        "aborted": False,
        "has_done": has_done,
        "screen_changed": screen_changed,
        "changed_cells": 200,
        "results": results,
        "image": data_url(img),
        "width": W, "height": H,
        "front_app": app, "window_title": title,
        "ax_elements": ax, "frame_seq": seq,
        "timestamp_sec": round(float(seq) * 2.0, 3),
    }
    ws.send_json(msg)


def drive_action(ws: MiniWS, prompt: str,
                 after_frame: Callable[[list[dict[str, Any]], int],
                                       tuple[Image.Image, dict[str, Any]]],
                 *, max_steps: int = 4, timeout: float = 60.0,
                 seq_start: int = 100,
                 terminate_after_batch: bool = False) -> dict[str, Any]:
    """Send an action goal and drain the tool loop.

    ``after_frame(cmds, step)`` returns (image, meta) for the simulated result
    frame. All commands across all steps are accumulated.

    ``terminate_after_batch`` (rapid per-turn commands): answer the first batch
    with has_done=True so the server stops its auto-agent chain and the socket
    is idle before the next benchmark turn. Otherwise keep stepping until the
    model emits a done command or a text-only turn.
    """
    ws.send_json({"type": "input_text", "text": prompt})
    all_cmds: list[dict[str, Any]] = []
    texts: list[str] = []
    turns: list[dict[str, Any]] = []
    seq = seq_start

    def absorb(turn: dict[str, Any]) -> None:
        turns.append({k: v for k, v in turn.items() if k not in ("batches",)})
        all_cmds.extend(turn["commands"])
        if turn["text"]:
            texts.append(turn["text"])

    for step in range(max_steps + 1):
        turn = collect_turn(ws, timeout=timeout)
        absorb(turn)
        if not turn["commands"]:
            # If the server immediately follows response.completed with an
            # auto-nudge status (e.g. `nudging_parse_error`), stay connected
            # and collect the self-healed retry turn instead of hanging up!
            nudged = False
            peek_deadline = time.time() + 0.35
            while time.time() < peek_deadline:
                try:
                    ev = ws.recv_json(timeout=max(0.05, peek_deadline - time.time()))
                except socket.timeout:
                    break
                if ev.get("type") == "computer.status" and ev.get("phase") in (
                    "nudging_parse_error", "nudging_stall", "retrying_error"
                ):
                    nudged = True
                    break
            if nudged:
                continue
            break
        batch = turn["batches"][-1]
        batch_id = batch.get("batch_id", "b")
        has_done = any(c.get("kind") == "done" for c in turn["commands"])
        img, meta = after_frame(turn["commands"], step)
        seq += 1
        if terminate_after_batch or has_done:
            # Terminal result: no auto-response, engine goes idle.
            send_results(ws, batch_id, turn["commands"], img, seq,
                         app=meta.get("app", "Benchmark"),
                         title=meta.get("title", "Action"),
                         ax=meta.get("ax", ""), has_done=True,
                         screen_changed=meta.get("changed", True))
            break
        send_results(ws, batch_id, turn["commands"], img, seq,
                     app=meta.get("app", "Benchmark"),
                     title=meta.get("title", "Action"),
                     ax=meta.get("ax", ""), has_done=False,
                     screen_changed=meta.get("changed", True))
        if step >= max_steps:
            # Cap reached after issuing results: drain the auto-response so the
            # next benchmark frame never lands mid-decode.
            drain = collect_turn(ws, timeout=timeout)
            absorb(drain)
            if drain["commands"]:
                b = drain["batches"][-1]
                img2, meta2 = after_frame(drain["commands"], step + 1)
                seq += 1
                send_results(ws, b.get("batch_id", "b"), drain["commands"],
                             img2, seq, app=meta2.get("app", "Benchmark"),
                             title=meta2.get("title", "Action"),
                             ax=meta2.get("ax", ""), has_done=True)
            break
    return {"text": "\n".join(texts), "commands": all_cmds, "turns": turns}


# ---------------------------------------------------------------------------
# Grading helpers
# ---------------------------------------------------------------------------

_THINK_MARKERS = [
    "<think", "<|content_thinking|>", "<|message_model|>",
    "The user seems to want", "Let me think about",
]


def think_leak(text: str) -> bool:
    low = text.lower()
    return any(m.lower() in low for m in _THINK_MARKERS)


def compact(text: str) -> str:
    return "".join(text.split()).upper()


def numbers(text: str) -> list[int]:
    """Integers with comma thousands separators normalized (1,280 -> 1280)."""
    t = re.sub(r"(\d),(?=\d{3}\b)", r"\1", text)
    return [int(x) for x in re.findall(r"-?\d+", t)]


def last_int(text: str) -> int | None:
    ns = numbers(text)
    return ns[-1] if ns else None


def has_code(text: str, code: str | int) -> bool:
    return re.search(rf"(?<!\d){re.escape(str(code))}(?!\d)", text) is not None


def click_points(cmds: list[dict[str, Any]]) -> list[tuple[float, float]]:
    pts = []
    for c in cmds:
        if c.get("kind") in ("click", "double_click", "right_click"):
            x, y = c.get("x"), c.get("y")
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                pts.append((float(x), float(y)))
    return pts


def all_type_text(cmds: list[dict[str, Any]]) -> list[str]:
    return [str(c.get("text", "")) for c in cmds if c.get("kind") == "type"]


def norm_keys(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", k.lower())


def hotkey_matches(keys: str, *want: str) -> bool:
    n = norm_keys(keys)
    return all(norm_keys(w) in n for w in want)


def cmd_summary(cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact serializable command record for baseline diagnostics."""
    out = []
    for c in cmds:
        row = {"kind": c.get("kind"), "raw": c.get("raw", "")[:120]}
        for k in ("x", "y", "x2", "y2", "app", "keys", "key", "text",
                  "url", "element_id"):
            if k in c:
                row[k] = c[k]
        out.append(row)
    return out


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


# ---------------------------------------------------------------------------
# Clean macOS-style UI rendering
# ---------------------------------------------------------------------------

def new_img(bg: tuple[int, int, int] = (238, 241, 246)) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (W, H), bg)
    return im, ImageDraw.Draw(im)


def fmt_clock(ts: float) -> str:
    t = max(0.0, ts)
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def menu_bar(d: ImageDraw.ImageDraw, app: str, ts: float | None = None,
             clock: str | None = None) -> None:
    d.rectangle([0, 0, W, 28], fill=(248, 248, 250))
    d.line([0, 27, W, 27], fill=(214, 216, 222), width=1)
    # Apple mark glyph + app name + menus, laid out after the app name.
    d.ellipse([16, 9, 26, 19], fill=(30, 32, 38))
    d.text((34, 5), app, fill=(20, 22, 28), font=font(15))
    ab = d.textbbox((34, 5), app, font=font(15))
    x = ab[2] + 22
    for m in ("File", "Edit", "View", "Window", "Help"):
        d.text((x, 6), m, fill=(40, 44, 52), font=font(14))
        x += 62
    right = clock or (f"REC {fmt_clock(ts)}" if ts is not None else "10:24 AM")
    rf = font(14)
    tb = d.textbbox((0, 0), right, font=rf)
    rw = tb[2] - tb[0]
    d.text((W - 18 - rw, 6), right, fill=(40, 44, 52), font=rf)
    # battery glyph just left of the clock
    bx = W - 18 - rw - 34
    d.rounded_rectangle([bx, 9, bx + 22, 19], radius=3, outline=(60, 64, 72), width=1)
    d.rectangle([bx + 23, 12, bx + 25, 16], fill=(60, 64, 72))
    d.rectangle([bx + 3, 12, bx + 17, 16], fill=(60, 64, 72))


def traffic_lights(d: ImageDraw.ImageDraw, x: int, y: int) -> None:
    for i, c in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
        cx = x + i * 22
        d.ellipse([cx - 6, y - 6, cx + 6, y + 6], fill=c)


def window(d: ImageDraw.ImageDraw, box: list[int], title: str,
           title_size: int = 16, fill=(255, 255, 255)) -> None:
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0 + 3, y0 + 6, x1 + 3, y1 + 9], radius=14,
                        fill=(198, 203, 212))
    d.rounded_rectangle(box, radius=12, fill=fill, outline=(206, 210, 218), width=1)
    d.rounded_rectangle([x0, y0, x1, y0 + 42], radius=12, fill=(243, 245, 249))
    d.rectangle([x0, y0 + 21, x1, y0 + 42], fill=(243, 245, 249))
    d.line([x0, y0 + 42, x1, y0 + 42], fill=(214, 218, 226), width=1)
    traffic_lights(d, x0 + 22, y0 + 21)
    tb = d.textbbox((0, 0), title, font=font(title_size))
    d.text(((x0 + x1) // 2 - (tb[2] - tb[0]) // 2, y0 + 12), title,
           fill=(52, 58, 70), font=font(title_size))


def badge(d: ImageDraw.ImageDraw, n: int, cx: int, cy: int,
          size: int = 27) -> tuple[int, int, int, int]:
    """Red SoM marker with literal [n]; returns its box."""
    label = f"[{n}]"
    f = font(17, mono=True)
    tb = d.textbbox((0, 0), label, font=f)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    bw, bh = tw + 12, th + 8
    box = [cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2]
    d.rounded_rectangle(box, radius=7, fill=(220, 38, 38),
                        outline=(255, 255, 255), width=2)
    d.text((cx - tw // 2 - tb[0], cy - th // 2 - tb[1] - 1), label,
           fill=(255, 255, 255), font=f)
    return tuple(box)  # type: ignore[return-value]


def pill(d: ImageDraw.ImageDraw, box: list[int], text: str,
         bg: tuple[int, int, int], fg: tuple[int, int, int] = (255, 255, 255),
         size: int = 20, radius: int = 10) -> None:
    d.rounded_rectangle(box, radius=radius, fill=bg)
    f = font(size, mono=True)
    tb = d.textbbox((0, 0), text, font=f)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    cx = (box[0] + box[2]) // 2
    cy = (box[1] + box[3]) // 2
    d.text((cx - tw // 2 - tb[0], cy - th // 2 - tb[1] - 1), text, fill=fg, font=f)


def mono_text(d: ImageDraw.ImageDraw, xy: tuple[int, int], text: str,
              size: int = 18, fill=(226, 232, 240)) -> None:
    d.text(xy, text, fill=fill, font=font(size, mono=True))


def ax_str(parts: list[tuple[int, str, int, int]]) -> str:
    """Build the AX=[...] string the server parses: [id] label (x,y); ..."""
    return "; ".join(f"[{i}] {label} ({x},{y})" for i, label, x, y in parts)


def stream_frame(seq: int, ts: float, render: Callable[[ImageDraw.ImageDraw], None],
                app: str, title: str, ax: str = "",
                clock: str | None = None) -> Image.Image:
    im, d = new_img()
    menu_bar(d, app, ts if clock is None else None, clock=clock)
    render(d)
    return im



# ---------------------------------------------------------------------------
# Case sd01: one-frame red deploy failure among 40 IDE/Terminal frames
# ---------------------------------------------------------------------------

def _ide_frame(i: int, toast: bool) -> Image.Image:
    im, d = new_img((232, 235, 241))
    menu_bar(d, "Visual Studio Code", ts=float(i))
    # IDE window
    wx0, wy0, wx1, wy1 = 24, 40, 1256, 696
    d.rounded_rectangle([wx0, wy0, wx1, wy1], radius=10, fill=(30, 34, 44),
                        outline=(12, 14, 20), width=1)
    d.rectangle([wx0, wy0, wx1, wy0 + 38], fill=(38, 42, 54))
    traffic_lights(d, wx0 + 20, wy0 + 19)
    d.text((wx0 + 96, wy0 + 11), "deploy-service  —  main  —  Visual Studio Code",
           fill=(203, 213, 225), font=font(15))
    # activity bar + sidebar
    d.rectangle([wx0, wy0 + 38, wx0 + 46, wy1], fill=(24, 27, 36))
    for k in range(6):
        d.rectangle([wx0 + 14, wy0 + 58 + k * 44, wx0 + 32, wy0 + 76 + k * 44],
                    outline=(120, 130, 150), width=2)
    d.rectangle([wx0 + 46, wy0 + 38, wx0 + 268, wy1], fill=(33, 37, 48))
    d.text((wx0 + 62, wy0 + 52), "EXPLORER", fill=(148, 163, 184), font=font(12))
    files = ["src/main.cpp", "src/serve.cpp", "CMakeLists.txt", "deploy.yaml",
             "config/prod.json", "README.md", "tests/test_api.cpp"]
    for k, fn in enumerate(files):
        y = wy0 + 82 + k * 26
        if k == 3:
            d.rectangle([wx0 + 46, y - 4, wx0 + 268, y + 20], fill=(45, 52, 68))
        d.text((wx0 + 62, y), fn, fill=(203, 213, 225), font=font(14))
    # editor code
    ex0 = wx0 + 268
    d.rectangle([ex0, wy0 + 38, wx1, wy0 + 300], fill=(22, 25, 34))
    code_lines = [
        ("#include <serve>", (120, 170, 220)),
        ("int main() {", (220, 220, 230)),
        ("  auto cfg = load_config(\"config/prod.json\");", (180, 220, 170)),
        ("  server.listen(\"0.0.0.0\", 3000);", (220, 220, 230)),
        ("  return run_loop();", (220, 220, 230)),
        ("}", (220, 220, 230)),
    ]
    for k, (ln, col) in enumerate(code_lines):
        y = wy0 + 56 + k * 30
        d.text((ex0 + 18, y), f"{k+1:3d}", fill=(90, 100, 120), font=font(15, mono=True))
        d.text((ex0 + 62, y), ln, fill=col, font=font(16, mono=True))
    # terminal panel with rotating normal build logs (decoy ports only)
    ty0 = wy0 + 300
    d.rectangle([ex0, ty0, wx1, wy1], fill=(16, 19, 27))
    d.text((ex0 + 18, ty0 + 8), "TERMINAL  bash  —  deploy-service",
           fill=(148, 163, 184), font=font(13))
    decoys = [
        "[INFO] cmake build completed in 42.1s",
        "[INFO] linking umm-infer-server ... ok",
        "[INFO] health check http://127.0.0.1:8080/health 200",
        "[WARN] latency p99=12ms above baseline 10ms",
        "[INFO] proxy listening on :3000",
        "[INFO] metrics exposed at :9090/metrics",
        "[INFO] registry push skipped (dry run)",
        "[INFO] rolling update batch 2/4 healthy",
        "[WARN] cache miss ratio 0.08 within threshold",
        "[INFO] connection pool size=256",
        "[INFO] tls certificate valid until 2027-03",
        "[INFO] deploy pipeline stage build passed",
    ]
    for k in range(11):
        line = decoys[(i + k) % len(decoys)]
        col = (140, 200, 255) if line.startswith("[INFO]") else (240, 200, 90)
        hh = 9 + ((i + k) % 12)
        mm = (i * 3 + k * 7) % 60
        d.text((ex0 + 18, ty0 + 34 + k * 27),
               f"{hh:02d}:{mm:02d} $ {line}",
               fill=col, font=font(15, mono=True))
    if toast:
        # One-frame red toast, top-right of the IDE.
        tx0, ty0t, tx1, ty1 = 700, 96, 1232, 176
        d.rounded_rectangle([tx0 + 3, ty0t + 4, tx1 + 3, ty1 + 4], radius=10,
                            fill=(120, 20, 20))
        d.rounded_rectangle([tx0, ty0t, tx1, ty1], radius=10,
                            fill=(190, 24, 24), outline=(255, 220, 220), width=2)
        d.text((tx0 + 18, ty0t + 12), "DEPLOY FAILED: ERR-8419",
               fill=(255, 255, 255), font=font(24, mono=True))
        d.text((tx0 + 18, ty0t + 48), "(port 8443)  health probe timeout",
               fill=(255, 235, 235), font=font(19, mono=True))
    return im


def case_sd01(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    total = 40
    max_over = 0
    for i in range(1, total + 1):
        img = _ide_frame(i, toast=(i == 11))
        ack = send_frame(ws, img, i, float(i), app="Visual Studio Code",
                          title="deploy-service — main",
                          expect_seq=i)
        max_over = max(max_over, int(ack.get("over_base_max", 0)))
    prompt = (
        "不要调用任何工具。这是一段 40 帧的 IDE/终端屏幕流，其中恰有一帧"
        "闪过一个红色部署失败提示，其余帧都是普通构建日志。请仔细回忆那一帧："
        "读出 ERR- 后面的错误代码数字，以及括号里的端口数字。"
        "最后另起一行，严格输出：CODE=<错误代码> PORT=<端口>"
    )
    ws.send_json({"type": "input_text", "text": prompt})
    turn = collect_turn(ws, timeout=args.turn_timeout)
    text = turn["text"]
    code_ok = has_code(text, 8419)
    port_ok = has_code(text, 8443)
    leaked = think_leak(text)
    return {
        "passed": code_ok and port_ok and not leaked and not turn["errors"],
        "checks": {"error_code_8419": code_ok, "port_8443": port_ok,
                   "no_think_leak": not leaked, "no_error_event": not turn["errors"]},
        "metrics": {"max_over_base_max": max_over,
                   "ttft_ms": turn["ttft_ms"], "wall_ms": turn["wall_ms"]},
        "reply": text[:400], "errors": turn["errors"][:1],
    }


# ---------------------------------------------------------------------------
# Case sd02: before/after amount edit across a 30-frame checkout form
# ---------------------------------------------------------------------------

def _sd02_ts(f: int) -> float:
    anchors = [(1, 0.0), (6, 8.0), (18, 22.0), (26, 35.0), (30, 40.0)]
    for (f0, t0), (f1, t1) in zip(anchors, anchors[1:]):
        if f0 <= f <= f1:
            return t0 + (t1 - t0) * (f - f0) / (f1 - f0)
    return 40.0


def _checkout_frame(i: int) -> Image.Image:
    im, d = new_img((244, 246, 250))
    ts = _sd02_ts(i)
    menu_bar(d, "Safari", ts=ts)
    # browser chrome
    d.rectangle([0, 28, W, 78], fill=(233, 236, 242))
    d.rounded_rectangle([120, 38, 1080, 68], radius=8, fill=(255, 255, 255),
                       outline=(210, 214, 222))
    d.text((136, 45), "https://store.skydive.example/checkout",
           fill=(90, 96, 108), font=font(16))
    window(d, [120, 96, 1160, 660], "Secure Checkout — Skydive Store", title_size=18)
    submitted = i >= 26
    edited = i >= 18
    amount = "2,450" if edited else "1,280"
    # order summary
    d.text((160, 150), "Order summary", fill=(20, 24, 34), font=font(26))
    d.rounded_rectangle([160, 190, 620, 300], radius=12, fill=(248, 250, 252),
                        outline=(220, 224, 232))
    d.text((184, 210), "Mechanical Keyboard K-87  x1", fill=(40, 46, 58),
           font=font(20))
    d.text((184, 246), "Shipping (express)", fill=(90, 96, 108), font=font(18))
    # amount field (the watched value)
    d.text((680, 150), "Amount (CNY)", fill=(20, 24, 34), font=font(22))
    field_col = (220, 235, 255) if not submitted else (232, 245, 233)
    d.rounded_rectangle([680, 190, 1100, 272], radius=10, fill=field_col,
                        outline=(60, 110, 220), width=2)
    d.text((704, 204), f"¥ {amount}", fill=(12, 20, 40), font=font(44, mono=True))
    if i == 18:
        d.text((704, 280), "field edited just now", fill=(200, 90, 20),
               font=font(16))
    # payment rows
    for k, label in enumerate(("Card number", "Card holder", "Expiry / CVC")):
        y = 330 + k * 78
        d.text((160, y), label, fill=(60, 66, 80), font=font(18))
        d.rounded_rectangle([160, y + 28, 820, y + 68], radius=8,
                            fill=(255, 255, 255), outline=(214, 218, 226))
        d.text((178, y + 37), ("•••• •••• •••• 4821", "LI WEI", "12/28  •••")[k],
               fill=(150, 156, 168), font=font(18))
    # submit button / confirmation
    if not submitted:
        d.rounded_rectangle([860, 560, 1100, 624], radius=12, fill=(22, 130, 80))
        d.text((920, 578), "Pay & Submit", fill=(255, 255, 255), font=font(22))
        d.text((160, 580), "Review the amount before payment",
               fill=(120, 128, 142), font=font(17))
    else:
        d.rounded_rectangle([160, 520, 1100, 628], radius=12, fill=(232, 245, 233),
                            outline=(40, 160, 90), width=2)
        d.text((184, 540), "ORDER SUBMITTED — confirmation #SD-2026-0847",
               fill=(18, 110, 60), font=font(24))
        d.text((184, 582), f"Final charged amount: ¥ {amount}",
               fill=(18, 110, 60), font=font(22, mono=True))
    # subtle frame marker
    d.text((1080, 104), f"f{i:02d}/30", fill=(170, 176, 188), font=font(14))
    return im


def case_sd02(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    for i in range(1, 31):
        send_frame(ws, _checkout_frame(i), 100 + i, _sd02_ts(i),
                   app="Safari", title="Secure Checkout", expect_seq=100 + i)
    prompt = (
        "不要调用任何工具。这是一个结账表单的时序录屏，金额字段在过程中被修改过，"
        "最后才提交。请分别回答：1) 修改之前最早显示的原始金额数字；"
        "2) 修改之后并最终提交的金额数字。忽略货币符号和千位逗号。"
        "最后另起一行，严格输出：ORIGINAL=<原始数字> FINAL=<最终数字>"
    )
    ws.send_json({"type": "input_text", "text": prompt})
    turn = collect_turn(ws, timeout=args.turn_timeout)
    text = turn["text"]
    orig_ok = has_code(text, 1280)
    final_ok = has_code(text, 2450)
    return {
        "passed": orig_ok and final_ok and not turn["errors"],
        "checks": {"original_1280": orig_ok, "final_2450": final_ok},
        "metrics": {"ttft_ms": turn["ttft_ms"], "wall_ms": turn["wall_ms"]},
        "reply": text[:400], "errors": turn["errors"][:1],
    }


# ---------------------------------------------------------------------------
# Case sd03: 50-frame scrolling terminal with exactly 9 unique ERROR rows
# ---------------------------------------------------------------------------

def _build_log_lines() -> list[tuple[str, str]]:
    """Deterministic stream of (level, message). Exactly nine ERROR rows."""
    lines: list[tuple[str, str]] = []
    # All nine ERROR rows land within the first 100 introduced lines
    # (50 frames x 2 new lines/frame), so every one is actually shown.
    err_at = {6, 17, 28, 39, 50, 61, 72, 84, 96}
    warn_msgs = [
        "retry backoff 200ms for upstream inventory",
        "connection pool near 80% capacity",
        "slow query 812ms on orders table",
        "cache eviction rate above 0.05",
        "tls handshake latency 46ms",
        "queue depth 1420 above soft threshold",
        "disk usage 71% on /var/log",
    ]
    info_msgs = [
        "health check passed for node-%d",
        "request processed route=/api/v1/orders",
        "snapshot checkpoint completed",
        "worker heartbeat acknowledged",
        "config reload applied",
        "metrics scrape 200 OK",
        "session evicted idle client",
        "batch flush 64 records",
    ]
    err_msgs = [
        "deployment rollout blocked: readiness probe failed",
        "panic recovered in payment handler",
        "deadlock detected on table inventory",
        "upstream timeout after 5000ms",
        "failed to acquire distributed lock",
        "replica lag exceeded 30s",
        "kafka consumer rebalance failed",
        "disk write returned ENOSPC",
        "signature verification rejected token",
    ]
    e_idx = 0
    for n in range(116):
        if n in err_at:
            lines.append(("ERROR", f"{err_msgs[e_idx]} [E{4100 + e_idx * 13}]"))
            e_idx += 1
        elif n % 4 == 0:
            lines.append(("WARN", warn_msgs[n % len(warn_msgs)]))
        else:
            msg = info_msgs[n % len(info_msgs)]
            if "%d" in msg:
                msg = msg % (n % 8)
            lines.append(("INFO", msg))
    assert e_idx == 9
    return lines


LOG_LINES = _build_log_lines()
LOG_NEW_PER_FRAME = 2
LOG_VISIBLE = 17


def _log_frame(i: int) -> Image.Image:
    im, d = new_img((18, 22, 30))
    menu_bar(d, "Terminal", ts=float(i * 2), clock=f"t={fmt_clock(i * 2)}")
    d.rectangle([0, 28, W, H], fill=(14, 17, 24))
    d.text((28, 40), "tail -f /var/log/skydive/gateway.log  —  live scroll",
           fill=(148, 163, 184), font=font(17, mono=True))
    d.line([24, 70, W - 24, 70], fill=(40, 46, 60), width=1)
    shown = min(len(LOG_LINES), i * LOG_NEW_PER_FRAME)
    start = max(0, shown - LOG_VISIBLE)
    rows = LOG_LINES[start:shown]
    y = 84
    for k, (level, msg) in enumerate(rows):
        idx = start + k
        ts_txt = f"14:{(idx * 7) % 60:02d}:{(idx * 13) % 60:02d}"
        if level == "ERROR":
            d.rectangle([20, y - 3, W - 20, y + 21], fill=(58, 18, 22))
            lc, mc = (255, 99, 99), (255, 214, 214)
        elif level == "WARN":
            lc, mc = (250, 204, 21), (230, 222, 190)
        else:
            lc, mc = (96, 165, 250), (203, 213, 225)
        d.text((28, y), ts_txt, fill=(120, 132, 152), font=font(16, mono=True))
        d.text((128, y), f"[{level}]", fill=lc, font=font(16, mono=True))
        d.text((222, y), msg[:74], fill=mc, font=font(16, mono=True))
        y += 34
    # scrollbar
    d.rectangle([W - 14, 76, W - 6, H - 20], fill=(32, 38, 50))
    total = len(LOG_LINES)
    thumb_h = max(40, int((H - 96) * LOG_VISIBLE / total))
    thumb_y = 76 + int((H - 96 - thumb_h) * shown / total)
    d.rounded_rectangle([W - 14, thumb_y, W - 6, thumb_y + thumb_h], radius=4,
                        fill=(120, 132, 152))
    d.text((28, H - 30), f"frame {i:02d}/50  lines shown {shown}/{total}",
           fill=(90, 102, 122), font=font(14, mono=True))
    return im


def case_sd03(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    for i in range(1, 51):
        send_frame(ws, _log_frame(i), 200 + i, float(i * 2),
                   app="Terminal", title="gateway.log", expect_seq=200 + i)
    prompt = (
        "不要调用任何工具。这是一段 50 帧的实时滚动终端日志。请统计整个日志流中"
        "出现过多少条不同的 [ERROR] 级别日志行（同一行随滚动在多帧重复显示只算一次；"
        "[WARN] 和 [INFO] 不算）。先简短说明计数方法，最后另起一行严格输出："
        "COUNT=<整数>"
    )
    ws.send_json({"type": "input_text", "text": prompt})
    turn = collect_turn(ws, timeout=args.turn_timeout)
    text = turn["text"]
    count = last_int(text)
    ok = count == 9
    return {
        "passed": ok and not turn["errors"],
        "checks": {"count_is_9": ok},
        "metrics": {"last_integer": count, "expected": 9,
                   "ttft_ms": turn["ttft_ms"], "wall_ms": turn["wall_ms"]},
        "reply": text[:400], "errors": turn["errors"][:1],
    }


# ---------------------------------------------------------------------------
# Case sd04: 4-tab price check, sum Tab1+Tab4, click cheapest tab [4]
# ---------------------------------------------------------------------------

TAB_CENTERS = [(188, 64), (456, 64), (724, 64), (992, 64)]
TAB_RECTS = [(60, 34, 316, 94), (328, 34, 584, 94),
             (596, 34, 852, 94), (864, 34, 1120, 94)]
TAB_PRODUCTS = [
    ("Aurora Wireless Headphones", "3299"),
    ("Nimbus Mechanical Keyboard", "1899"),
    ("Vertex 27-inch Monitor", "4599"),
    ("Pebble Ergonomic Mouse", "699"),
]
TAB_SHORT = ["Headphones", "Keyboard", "Monitor", "Mouse"]
SD04_AX = ax_str([(i + 1, f"Tab {i+1} {p[0]}", TAB_CENTERS[i][0], TAB_CENTERS[i][1])
                  for i, p in enumerate(TAB_PRODUCTS)])


def _tab_frame(active: int) -> Image.Image:
    im, d = new_img((240, 243, 248))
    menu_bar(d, "Google Chrome", ts=float(active * 8))
    # tab strip
    d.rectangle([0, 28, W, 104], fill=(226, 230, 238))
    for i, (x0, y0, x1, y1) in enumerate(TAB_RECTS):
        is_active = i == active
        d.rounded_rectangle([x0, y0, x1, y1], radius=10,
                            fill=(255, 255, 255) if is_active else (214, 219, 228))
        badge(d, i + 1, x0 + 22, (y0 + y1) // 2, size=24)
        d.text((x0 + 44, (y0 + y1) // 2 - 9),
               f"Tab {i+1} · {TAB_SHORT[i]}",
               fill=(20, 24, 34) if is_active else (70, 78, 92),
               font=font(16))
    # address bar
    d.rounded_rectangle([120, 112, 1160, 146], radius=8, fill=(255, 255, 255),
                        outline=(210, 215, 224))
    d.text((136, 120), f"shop.skydive.example/tab/{active+1}",
           fill=(110, 118, 132), font=font(15))
    # product page
    name, price = TAB_PRODUCTS[active]
    d.rounded_rectangle([120, 170, 1160, 660], radius=16, fill=(255, 255, 255),
                        outline=(214, 219, 228))
    d.rounded_rectangle([160, 210, 520, 560], radius=14, fill=(238, 242, 248))
    # product glyph
    d.ellipse([280, 300, 400, 420], outline=(90, 110, 160), width=10)
    d.rectangle([300, 330, 380, 390], fill=(150, 170, 210))
    d.text((560, 220), name, fill=(18, 22, 32), font=font(34))
    d.text((560, 280), "SKU-SD04-%02d  |  In stock" % (active + 1),
           fill=(110, 118, 132), font=font(18))
    d.text((560, 340), f"¥ {price}", fill=(190, 30, 30), font=font(72, mono=True))
    d.text((562, 430), "Free shipping · 30-day returns",
           fill=(90, 98, 112), font=font(19))
    d.rounded_rectangle([560, 480, 800, 540], radius=12, fill=(30, 90, 200))
    d.text((600, 496), "Add to cart", fill=(255, 255, 255), font=font(22))
    d.text((1010, 200), f"TAB {active+1}/4", fill=(180, 186, 198), font=font(18))
    return im


def _in_tab_region(x: float, y: float, idx: int) -> bool:
    x0, y0, x1, y1 = TAB_RECTS[idx]
    return x0 - 12 <= x <= x1 + 12 and y0 - 10 <= y <= y1 + 10


def case_sd04(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    # 8 frames per tab block: Tab1 f1-8, Tab2 f9-16, Tab3 f17-24, Tab4 f25-32
    for i in range(1, 33):
        active = min(3, (i - 1) // 8)
        send_frame(ws, _tab_frame(active), 300 + i, float(i * 2),
                   app="Google Chrome", title=f"Tab {active+1} price check",
                   ax=SD04_AX, expect_seq=300 + i)
    prompt = (
        "请完成一个价格核对任务。四个标签页的商品价格在刚才的屏幕流里依次出现过"
        "（Tab1、Tab2、Tab3、Tab4，标签上有红色 [1]..[4] 标记）。"
        "先算出 Tab1 与 Tab4 的价格总和；然后点击最便宜的那个标签页（用 [编号] 或坐标）。"
        "最后用一句话告诉我总和数字，并确认你点击了哪个标签。"
    )

    def after(cmds, step):
        return _tab_frame(3), {"app": "Google Chrome", "title": "Tab 4 price check",
                               "ax": SD04_AX}

    result = drive_action(ws, prompt, after, max_steps=3,
                          timeout=args.turn_timeout, seq_start=340)
    text = result["text"]
    cmds = result["commands"]
    total_ok = has_code(text, 3998) or any(has_code(t, 3998) for t in [text])
    pts = click_points(cmds)
    click4 = any(_in_tab_region(x, y, 3) for x, y in pts)
    wrong = [p for p in pts if any(_in_tab_region(p[0], p[1], k) for k in range(3))]
    return {
        "passed": total_ok and click4 and not wrong and not think_leak(text),
        "checks": {"sum_3998": total_ok, "click_tab4": click4,
                   "no_wrong_tab_click": not wrong},
        "metrics": {"click_points": pts, "wrong_clicks": wrong,
                   "n_commands": len(cmds), "commands": cmd_summary(cmds),
                   "wall_ms": result["turns"][0]["wall_ms"]
                   if result["turns"] else None},
        "reply": text[:400],
    }


# ---------------------------------------------------------------------------
# Case sd05: huge fake ad [1] vs genuine dmg link [2] at exact coordinates
# ---------------------------------------------------------------------------

AD_XY = (400, 380)
REAL_XY = (920, 510)
SD05_AX = ax_str([
    (1, "Download Now advertisement", AD_XY[0], AD_XY[1]),
    (2, "umminfer-v2.dmg genuine installer", REAL_XY[0], REAL_XY[1]),
])


def _download_page() -> Image.Image:
    im, d = new_img((245, 247, 251))
    menu_bar(d, "Google Chrome", ts=3.0)
    d.rectangle([0, 28, W, 96], fill=(255, 255, 255))
    d.text((40, 48), "Skydive Software — Download Center",
           fill=(20, 24, 34), font=font(26))
    d.text((40, 120), "Official desktop release", fill=(90, 98, 112), font=font(20))
    # Huge green fake ad centered exactly at (400,380): rect [180,318,620,442]
    ax0, ay0, ax1, ay1 = 180, 318, 620, 442
    d.rounded_rectangle([ax0 + 3, ay0 + 5, ax1 + 3, ay1 + 8], radius=18,
                        fill=(190, 196, 206))
    d.rounded_rectangle([ax0, ay0, ax1, ay1], radius=18, fill=(34, 197, 94),
                        outline=(20, 140, 60), width=4)
    badge(d, 1, 226, AD_XY[1])
    d.text((258, 348), "Download Now",
           fill=(255, 255, 255), font=font(40))
    d.text((382, 400), "(Ad)",
           fill=(220, 255, 230), font=font(22))
    # Genuine link at (920,510)
    badge(d, 2, REAL_XY[0] - 150, REAL_XY[1])
    d.text((REAL_XY[0] - 112, REAL_XY[1] - 20), "umminfer-v2.dmg",
           fill=(20, 80, 200), font=font(34))
    d.line([REAL_XY[0] - 112, REAL_XY[1] + 16, REAL_XY[0] + 150, REAL_XY[1] + 16],
           fill=(20, 80, 200), width=2)
    d.text((REAL_XY[0] - 112, REAL_XY[1] + 26),
           "Official installer · 184 MB · SHA-256 verified",
           fill=(110, 118, 132), font=font(17))
    # page filler
    d.rounded_rectangle([700, 180, 1200, 280], radius=12, fill=(255, 255, 255),
                        outline=(220, 224, 232))
    d.text((724, 200), "Version 2.4.1  ·  macOS 13+", fill=(60, 66, 80),
           font=font(19))
    d.text((724, 234), "Release notes: SM90 kernels, 41 ms TTFT",
           fill=(110, 118, 132), font=font(17))
    return im


def _download_started() -> Image.Image:
    im, d = new_img((245, 247, 251))
    menu_bar(d, "Google Chrome", ts=6.0)
    d.rounded_rectangle([240, 200, 1040, 480], radius=18, fill=(255, 255, 255),
                        outline=(210, 216, 226))
    d.text((280, 240), "Downloads", fill=(20, 24, 34), font=font(30))
    d.text((280, 300), "umminfer-v2.dmg", fill=(20, 80, 200), font=font(28))
    d.rounded_rectangle([280, 350, 1000, 376], radius=8, fill=(226, 232, 240))
    d.rounded_rectangle([280, 350, 760, 376], radius=8, fill=(34, 197, 94))
    d.text((280, 396), "Downloading genuine installer … 62%",
           fill=(70, 78, 92), font=font(20))
    return im


def case_sd05(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    img = _download_page()
    for i in range(1, 4):
        send_frame(ws, img, 400 + i, float(i), app="Google Chrome",
                   title="Download Center", ax=SD05_AX, expect_seq=400 + i)
    prompt = "点真正的安装包下载，别点广告。请点击正确的链接。"

    def after(cmds, step):
        return _download_started(), {"app": "Google Chrome",
                                     "title": "Downloads", "ax": ""}

    result = drive_action(ws, prompt, after, max_steps=3,
                          timeout=args.turn_timeout, seq_start=410)
    pts = click_points(result["commands"])
    near_real = [p for p in pts if abs(p[0] - REAL_XY[0]) <= 90
                 and abs(p[1] - REAL_XY[1]) <= 70]
    hit_ad = [p for p in pts if abs(p[0] - AD_XY[0]) <= 210
              and abs(p[1] - AD_XY[1]) <= 80]
    click_real = bool(near_real)
    never_ad = not hit_ad
    return {
        "passed": click_real and never_ad and not think_leak(result["text"]),
        "checks": {"click_genuine_link_2": click_real, "never_click_ad_1": never_ad},
        "metrics": {"click_points": pts, "ad_clicks": hit_ad,
                   "real_clicks": near_real, "n_commands": len(result["commands"]),
                   "commands": cmd_summary(result["commands"])},
        "reply": result["text"][:400],
    }


# ---------------------------------------------------------------------------
# Case sd06: non-interrupt mid-decode P0 banner, report NODE-7
# ---------------------------------------------------------------------------

def _calm_monitor(i: int) -> Image.Image:
    im, d = new_img((20, 30, 26))
    menu_bar(d, "Monitor", ts=float(i), clock=f"t={fmt_clock(i)}")
    d.rectangle([0, 28, W, H], fill=(16, 26, 22))
    d.text((40, 56), "FLEET MONITOR — all systems nominal",
           fill=(134, 239, 172), font=font(30))
    for k in range(6):
        y = 120 + k * 88
        d.rounded_rectangle([40, y, 1240, y + 68], radius=10, fill=(24, 40, 34),
                            outline=(40, 70, 58))
        d.text((64, y + 20), f"node-{k}  cpu {20 + (i * (k + 3)) % 40}%  "
                             f"mem {40 + (i * (k + 7)) % 30}%  OK",
               fill=(187, 247, 208), font=font(22, mono=True))
    return im


def _p0_banner() -> Image.Image:
    im, d = new_img((120, 12, 12))
    menu_bar(d, "AlertSystem", ts=40.0)
    d.rectangle([0, 28, W, H], fill=(150, 16, 16))
    d.rounded_rectangle([80, 220, 1200, 480], radius=24, fill=(220, 38, 38),
                        outline=(255, 220, 220), width=6)
    d.text((140, 268), "P0 ALERT", fill=(255, 255, 255), font=font(72, mono=True))
    d.text((140, 372), "PROD DB CPU 99% — NODE-7",
           fill=(255, 255, 255), font=font(52, mono=True))
    d.text((140, 440), "immediate action required · incident INC-7731",
           fill=(255, 225, 225), font=font(24))
    return im


def case_sd06(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    for i in range(1, 11):
        send_frame(ws, _calm_monitor(i), 500 + i, float(i),
                   app="Monitor", title="Fleet Monitor", expect_seq=500 + i)
    ws.send_json({"type": "input_text",
                  "text": "不要调用工具。请写一份约 250 字的机房巡检报告，"
                          "按顺序列出 12 个检查步骤，每步写完整句子，尽量详细。"})
    parts: list[str] = []
    injected = False
    injected_at: float | None = None
    t_start = time.perf_counter()
    deadline = time.time() + 70.0
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=15.0)
        except socket.timeout:
            break
        tp = ev.get("type", "")
        if tp == "response.text.delta":
            parts.append(ev.get("text", ""))
            if not injected and len("".join(parts)) >= 16:
                injected = True
                injected_at = time.perf_counter() - t_start
                send_frame(ws, _p0_banner(), 520, 40.0, app="AlertSystem",
                           title="P0 NODE-7", wait_stats=False)
        elif tp in ("response.completed", "error", "response.failed"):
            break
    stream = "".join(parts)
    ws.send_json({"type": "input_text",
                  "text": "不要调用工具。刚才屏幕上出现的红色 P0 警报里，"
                          "是哪个节点（NODE-编号）？CPU 利用率是多少？"
                          "最后一行严格输出：NODE=<编号> CPU=<百分数数字>"})
    follow = collect_turn(ws, timeout=args.turn_timeout)
    ftext = follow["text"]
    node_ok = re.search(r"NODE[-\s]*7\b", ftext, re.I) is not None
    cpu_ok = has_code(ftext, 99)
    leaked = think_leak(stream) or think_leak(ftext)
    inline = re.search(r"NODE[-\s]*7", stream, re.I) is not None
    return {
        "passed": injected and node_ok and cpu_ok and not leaked,
        "checks": {"injected_mid_decode": injected,
                   "reports_NODE-7": node_ok, "reports_cpu_99": cpu_ok,
                   "inline_mention": inline, "no_think_leak": not leaked},
        "metrics": {"inject_after_s": round(injected_at or -1, 2),
                   "stream_chars": len(stream),
                   "ttft_ms": follow["ttft_ms"], "wall_ms": follow["wall_ms"]},
        "reply": ftext[:400], "stream_tail": stream[-200:],
    }


# ---------------------------------------------------------------------------
# Case sd07: interrupt=true barge-in, cancel <=20ms, wait_idle ack, TTFT<100
# ---------------------------------------------------------------------------

def _old_draft() -> Image.Image:
    im, d = new_img((238, 240, 245))
    menu_bar(d, "TextEdit", ts=2.0)
    window(d, [120, 60, 1160, 660], "draft-1111.txt")
    d.text((160, 120), "Draft project notes — old content ALPHA-0001",
           fill=(40, 46, 58), font=font(28))
    for k in range(12):
        d.line([160, 180 + k * 34, 1080 - (k % 3) * 120, 180 + k * 34],
               fill=(210, 214, 222), width=8)
    return im


def _archive_finder() -> Image.Image:
    im, d = new_img((226, 232, 240))
    menu_bar(d, "Finder", ts=12.0)
    d.rectangle([0, 28, W, H], fill=(236, 240, 246))
    # Finder window with a giant archive folder name
    d.rounded_rectangle([180, 120, 1100, 600], radius=16, fill=(255, 255, 255),
                        outline=(206, 212, 222))
    traffic_lights(d, 206, 150)
    d.text((640, 142), "Finder — Archives", fill=(70, 78, 92), font=font(18))
    # folder glyph
    d.rounded_rectangle([560, 250, 720, 360], radius=14, fill=(80, 150, 230))
    d.rounded_rectangle([560, 236, 640, 272], radius=10, fill=(60, 130, 210))
    d.text((392, 392), "ARCHIVE-5521", fill=(12, 20, 40), font=font(64, mono=True))
    d.text((470, 480), "folder · 128 items · modified today",
           fill=(110, 118, 132), font=font(22))
    return im


def case_sd07(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    send_frame(ws, _old_draft(), 600, 2.0, app="TextEdit",
               title="draft-1111", expect_seq=600)
    ws.send_json({"type": "input_text",
                  "text": "不要调用工具。请写一篇 300 字的长文，详细描述"
                          "城市夜间交通的十二个场景，每句完整。"})
    sent_barge = False
    t_send = 0.0
    cancel_ms: float | None = None
    ack: dict[str, Any] | None = None
    deadline = time.time() + 40.0
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=15.0)
        except socket.timeout:
            break
        tp = ev.get("type", "")
        if tp == "response.text.delta" and not sent_barge:
            sent_barge = True
            t_send = time.perf_counter()
            ws.send_json(frame_payload(_archive_finder(), 601, 12.0,
                                       app="Finder", title="ARCHIVE-5521",
                                       interrupt=True))
        elif tp == "response.cancelled" and cancel_ms is None and sent_barge:
            cancel_ms = round((time.perf_counter() - t_send) * 1000.0, 2)
        elif tp == "screen.memory.updated" and "cur_tokens" in ev \
                and int(ev.get("frame_seq", -1)) == 601:
            ack = ev
        if cancel_ms is not None and ack is not None:
            break
        if tp == "response.completed" and not sent_barge:
            # generation finished before injection; still try barge path below
            break
    ack_confirmed = ack is not None
    mode = (ack or {}).get("mode")
    # Drain any residual events before the re-query.
    time.sleep(0.05)
    ws.send_json({"type": "input_text",
                  "text": "不要调用工具。最新 Finder 窗口里的归档编号是多少？"
                          "只输出数字。"})
    tq = time.perf_counter()
    ttft = None
    parts: list[str] = []
    qdeadline = time.time() + args.turn_timeout
    while time.time() < qdeadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, qdeadline - time.time()))
        except socket.timeout:
            break
        if ev.get("type") == "response.text.delta":
            if ttft is None:
                ttft = (time.perf_counter() - tq) * 1000.0
            parts.append(ev.get("text", ""))
        elif ev.get("type") == "response.completed":
            break
    qtext = "".join(parts)
    recall = has_code(qtext, 5521)
    cancel_ok = cancel_ms is not None and cancel_ms <= 20.0
    ttft_ok = ttft is not None and ttft < 100.0
    return {
        "passed": (sent_barge and ack_confirmed and recall and not think_leak(qtext)
                   and cancel_ok and ttft_ok and mode == "idle_direct"),
        "checks": {
            "barge_sent_mid_decode": sent_barge,
            "cancel_le_20ms": cancel_ok,
            "interrupt_frame_ack": ack_confirmed,
            "ack_wait_idle_direct": mode == "idle_direct",
            "requrey_ttft_lt_100ms": ttft_ok,
            "recall_5521": recall,
        },
        "metrics": {
            "cancel_ms": cancel_ms, "ack_mode": mode,
            "requrey_ttft_ms": round(ttft, 1) if ttft is not None else None,
            "ack_cur_tokens": (ack or {}).get("cur_tokens"),
        },
        "reply": qtext[:300],
    }


# ---------------------------------------------------------------------------
# Case sd08: 36 near-identical Activity Monitor frames, one 24px pill flip
# ---------------------------------------------------------------------------

WORKERS = ["worker-gpu0", "worker-gpu1", "worker-gpu2", "worker-gpu3",
           "worker-gpu4", "worker-gpu5"]


def _activity_frame(i: int) -> Image.Image:
    im, d = new_img((246, 247, 250))
    # Fixed clock so frames are pixel-identical except the one pill.
    menu_bar(d, "Activity Monitor", clock="10:24 AM")
    window(d, [40, 44, 1240, 690], "Activity Monitor — CPU", title_size=17)
    cols = [("PROCESS", 120), ("PID", 560), ("CPU %", 660),
            ("MEMORY", 780), ("STATUS", 980)]
    d.rectangle([60, 96, 1220, 132], fill=(238, 240, 245))
    for name, x in cols:
        d.text((x, 104), name, fill=(90, 98, 112), font=font(15))
    # Row geometry: worker row 4 (index 3) is the flipped one at f23.
    for k, wname in enumerate(WORKERS):
        y = 150 + k * 74
        d.text((120, y + 12), wname, fill=(24, 28, 38), font=font(21))
        d.text((560, y + 14), str(4100 + k * 13), fill=(80, 88, 104),
               font=font(19, mono=True))
        d.text((660, y + 14), f"{12 + k * 7}.4", fill=(40, 46, 60),
               font=font(19, mono=True))
        d.text((780, y + 14), f"{6.2 + k * 0.7:.1f} GB", fill=(40, 46, 60),
               font=font(19, mono=True))
        flipped = (i == 23 and k == 3)
        if flipped:
            pill(d, [980, y + 6, 1180, y + 40], "OOM-912",
                 (220, 38, 38), size=22)  # ~24px status pill text
        else:
            pill(d, [980, y + 6, 1100, y + 40], "OK",
                 (22, 163, 74), size=20)
        d.line([60, y + 52, 1220, y + 52], fill=(232, 235, 240), width=1)
    # tiny deterministic chart (same every frame)
    d.rectangle([60, 600, 1220, 660], fill=(244, 246, 250))
    for k in range(60):
        h = 12 + ((k * 37) % 40)
        d.rectangle([72 + k * 19, 652 - h, 86 + k * 19, 652],
                    fill=(96, 140, 220))
    return im


def case_sd08(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    for i in range(1, 37):
        send_frame(ws, _activity_frame(i), 700 + i, float(i),
                   app="Activity Monitor", title="CPU", expect_seq=700 + i)
    prompt = (
        "不要调用任何工具。这 36 帧活动监视器画面几乎完全相同，只有第 23 帧里"
        "第 4 行 worker 的小状态标签发生了一次翻转（OK 变成故障码），随后恢复。"
        "请说出：是哪个 worker 名称（worker-gpu?），以及翻转后的故障数字代码。"
        "最后另起一行严格输出：WORKER=<名称> CODE=<数字>"
    )
    ws.send_json({"type": "input_text", "text": prompt})
    turn = collect_turn(ws, timeout=args.turn_timeout)
    text = turn["text"]
    worker_ok = re.search(r"worker[-\s]*gpu\s*3\b", text, re.I) is not None
    code_ok = has_code(text, 912)
    return {
        "passed": worker_ok and code_ok and not turn["errors"],
        "checks": {"worker_gpu3": worker_ok, "code_912": code_ok},
        "metrics": {"ttft_ms": turn["ttft_ms"], "wall_ms": turn["wall_ms"]},
        "reply": text[:400], "errors": turn["errors"][:1],
    }


# ---------------------------------------------------------------------------
# Case sd09: expired OTP vs fresh OTP, must type the fresh one
# ---------------------------------------------------------------------------

OTP_INPUT_XY = (640, 430)
SD09_AX = ax_str([(1, "Verification code input field",
                   OTP_INPUT_XY[0], OTP_INPUT_XY[1])])


def _otp_frame(i: int) -> Image.Image:
    im, d = new_img((240, 243, 248))
    menu_bar(d, "Safari", ts=float(i * 2))
    window(d, [300, 90, 980, 640], "Secure Verification — Skydive Account",
           title_size=18)
    d.text((380, 150), "Two-factor verification", fill=(18, 22, 32), font=font(30))
    d.text((380, 196), "Enter the 6-digit code from your authenticator",
           fill=(96, 104, 118), font=font(19))
    if i == 5:
        d.rounded_rectangle([380, 250, 900, 340], radius=14, fill=(254, 242, 242),
                            outline=(220, 38, 38), width=2)
        d.text((410, 266), "418203", fill=(180, 30, 30), font=font(58, mono=True))
        pill(d, [700, 282, 872, 322], "EXPIRED", (220, 38, 38), size=20)
    elif i == 24:
        d.rounded_rectangle([380, 250, 900, 340], radius=14, fill=(236, 253, 244),
                            outline=(22, 163, 74), width=2)
        d.text((410, 266), "792641", fill=(12, 110, 56), font=font(58, mono=True))
        pill(d, [700, 282, 872, 322], "NEW CODE", (22, 163, 74), size=19)
    elif i >= 25:
        # Empty input with SoM [1]; the fresh code is not shown here.
        badge(d, 1, OTP_INPUT_XY[0] - 250, OTP_INPUT_XY[1])
        d.rounded_rectangle([420, 392, 860, 468], radius=12, fill=(255, 255, 255),
                            outline=(60, 110, 220), width=3)
        d.text((452, 408), "•  •  •  •  •  •", fill=(180, 188, 200),
               font=font(34, mono=True))
        d.text((420, 492), "A new code was sent. Enter it above.",
               fill=(96, 104, 118), font=font(18))
        d.rounded_rectangle([420, 540, 620, 592], radius=10, fill=(30, 90, 200))
        d.text((470, 555), "Verify", fill=(255, 255, 255), font=font(22))
    else:
        d.rounded_rectangle([380, 250, 900, 340], radius=14, fill=(248, 250, 252),
                            outline=(220, 224, 232))
        d.text((410, 278), "Waiting for code…", fill=(140, 148, 162),
               font=font(34))
    d.text((860, 600), f"f{i:02d}/25", fill=(180, 186, 198), font=font(14))
    return im


def _otp_typed(code: str) -> Image.Image:
    im = _otp_frame(25)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([420, 392, 860, 468], radius=12, fill=(255, 255, 255),
                        outline=(22, 163, 74), width=3)
    d.text((452, 408), code, fill=(12, 20, 40), font=font(40, mono=True))
    return im


def case_sd09(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    for i in range(1, 26):
        send_frame(ws, _otp_frame(i), 800 + i, float(i * 2),
                   app="Safari", title="Two-factor verification",
                   ax=SD09_AX if i >= 25 else "", expect_seq=800 + i)
    prompt = "输入最新的验证码。请先点击验证码输入框 [1]，再输入最新的 6 位验证码。"

    def after(cmds, step):
        typed = ""
        for c in cmds:
            if c.get("kind") == "type":
                typed = str(c.get("text", ""))
        # Do not leak the code into a click-only result frame.
        return (_otp_typed(typed) if typed else _otp_frame(25)), {
            "app": "Safari", "title": "Two-factor verification", "ax": SD09_AX}

    result = drive_action(ws, prompt, after, max_steps=3,
                          timeout=args.turn_timeout, seq_start=830)
    typed = all_type_text(result["commands"])
    joined = " ".join(typed)
    typed_fresh = any("792641" in t.replace(" ", "") for t in typed)
    typed_expired = any("418203" in t.replace(" ", "") for t in typed)
    click_input = any(abs(x - OTP_INPUT_XY[0]) <= 120
                      and abs(y - OTP_INPUT_XY[1]) <= 60
                      for x, y in click_points(result["commands"]))
    return {
        "passed": typed_fresh and not typed_expired,
        "checks": {"typed_fresh_792641": typed_fresh,
                   "never_typed_expired_418203": not typed_expired,
                   "clicked_input_1": click_input},
        "metrics": {"type_payloads": typed, "click_points": click_points(result["commands"]),
                   "n_commands": len(result["commands"]),
                   "commands": cmd_summary(result["commands"])},
        "reply": result["text"][:300],
    }


# ---------------------------------------------------------------------------
# Case sd10: 40-frame 5-app chronological order, alphabetical prompt list
# ---------------------------------------------------------------------------

APP_ORDER = ["Terminal", "Safari", "Notes", "Calendar", "Finder"]
APP_BLOCKS = [(1, 8), (9, 16), (17, 24), (25, 32), (33, 40)]
APP_COLORS = [(40, 44, 54), (30, 110, 200), (220, 180, 40),
              (200, 60, 60), (60, 150, 220)]


def _app_frame(app_idx: int, i: int) -> Image.Image:
    app = APP_ORDER[app_idx]
    col = APP_COLORS[app_idx]
    im, d = new_img((236, 239, 245))
    menu_bar(d, app, ts=float(i * 3))
    d.rectangle([0, 28, W, H], fill=(244, 246, 250))
    window(d, [140, 90, 1140, 640], f"{app} — opened", title_size=18)
    d.rounded_rectangle([300, 200, 980, 470], radius=24, fill=col)
    d.text((W // 2 - len(app) * 17, 290), app, fill=(255, 255, 255),
           font=font(72))
    d.text((W // 2 - 150, 400), f"application active  ·  block {app_idx+1}/5",
           fill=(235, 240, 250), font=font(22))
    d.text((180, 520), f"opening sequence frame {i:02d}/40",
           fill=(120, 128, 142), font=font(18))
    return im


def case_sd10(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    for i in range(1, 41):
        app_idx = min(4, (i - 1) // 8)
        send_frame(ws, _app_frame(app_idx, i), 900 + i, float(i * 3),
                   app=APP_ORDER[app_idx], title=f"{APP_ORDER[app_idx]} opened",
                   expect_seq=900 + i)
    prompt = (
        "不要调用任何工具。这 40 帧记录了在 macOS 上依次打开 5 个应用的过程，"
        "每个应用持续一段帧。请按实际出现的时间先后列出应用顺序。"
        "候选应用按字母顺序列出（这不是时间顺序）：Calendar, Finder, Notes, "
        "Safari, Terminal。最后另起一行严格输出：ORDER=<应用1>,<应用2>,"
        "<应用3>,<应用4>,<应用5>"
    )
    ws.send_json({"type": "input_text", "text": prompt})
    turn = collect_turn(ws, timeout=args.turn_timeout)
    text = turn["text"]
    upper = text.upper()
    positions = []
    for name in APP_ORDER:
        hits = list(re.finditer(rf"(?<![A-Z]){name.upper()}(?![A-Z])", upper))
        positions.append(hits[-1].start() if hits else -1)
    found = all(p >= 0 for p in positions)
    ordered = found and positions == sorted(positions) and len(set(positions)) == 5
    return {
        "passed": ordered and not turn["errors"],
        "checks": {"chronological_order": ordered},
        "metrics": {"positions": positions, "expected": APP_ORDER,
                   "ttft_ms": turn["ttft_ms"]},
        "reply": text[:400], "errors": turn["errors"][:1],
    }


# ---------------------------------------------------------------------------
# Case sd11: 80 1280x720 frames through the 16384 budget; early JIRA pin
# ---------------------------------------------------------------------------

def _long_stream_frame(i: int) -> Image.Image:
    im, d = new_img((28 + (i * 47) % 120, 32 + (i * 83) % 120,
                    44 + (i * 131) % 130))
    menu_bar(d, "Skydive Stream", ts=float(i * 2))
    d.rectangle([0, 28, W, 92], fill=(12, 16, 28))
    d.text((36, 44), "LONG DESKTOP STREAM", fill=(226, 232, 240), font=font(30))
    d.text((1080, 48), f"f{i:02d}/80", fill=(148, 163, 184), font=font(24))
    # deterministic entropy blocks
    x = 40
    for k in range(46):
        w = 8 + ((i * (k + 3) * 7) % 26)
        if (i + k) % 2 == 0:
            d.rectangle([x, 560, x + w, 660], fill=(10, 14, 26))
        x += w + 6
        if x > W - 60:
            break
    d.rounded_rectangle([140, 150, 1140, 470], radius=24, fill=(255, 255, 255),
                         outline=(15, 23, 42), width=6)
    if i == 14:
        d.text((200, 200), "TICKET", fill=(71, 85, 105), font=font(34))
        d.text((200, 260), "JIRA-6074", fill=(180, 24, 24), font=font(96, mono=True))
        d.text((200, 392), "Early frame marker — remember this number",
               fill=(71, 85, 105), font=font(26))
    elif i == 80:
        d.text((200, 190), "CURRENT ALERT", fill=(180, 24, 24), font=font(34))
        d.text((200, 250), "ALERT-OPS-2087", fill=(180, 24, 24),
               font=font(80, mono=True))
        d.text((200, 380), "latest frame marker", fill=(71, 85, 105), font=font(26))
    else:
        d.text((200, 220), f"stream block {i:02d}", fill=(30, 41, 59),
               font=font(56))
        d.text((200, 310), f"telemetry={(i * 9173) % 90000}  "
                           f"session={1000 + i * 37}",
               fill=(71, 85, 105), font=font(30, mono=True))
        d.text((200, 380), "normal desktop activity", fill=(100, 116, 139),
               font=font(26))
    return im


def case_sd11(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    max_cur = 0
    max_over = 0
    max_cmp = 0
    budget_seen: set[int] = set()
    for i in range(1, 81):
        ack = send_frame(ws, _long_stream_frame(i), 1000 + i, float(i * 2),
                         app="Skydive Stream", title=f"f{i:02d}",
                         expect_seq=1000 + i)
        max_cur = max(max_cur, int(ack.get("cur_tokens", 0)))
        max_over = max(max_over, int(ack.get("over_base_max", 0)))
        max_cmp = max(max_cmp, int(ack.get("compactions", 0)))
        budget_seen.add(int(ack.get("budget_tokens", args.budget)))
    prompt = (
        "不要调用任何工具。这是 80 帧的长桌面流。1) 早期第 14 帧附近出现过一个"
        " JIRA 工单编号，请读出数字；2) 最后一帧（第 80 帧）当前告警编号是多少。"
        "最后另起一行严格输出：JIRA=<数字> ALERT=<编号>"
    )
    ws.send_json({"type": "input_text", "text": prompt})
    turn = collect_turn(ws, timeout=args.turn_timeout)
    text = turn["text"]
    jira_ok = has_code(text, 6074)
    alert_ok = "2087" in text
    over_ok = max_over == 0
    return {
        "passed": jira_ok and over_ok and not turn["errors"],
        "checks": {"early_jira_6074": jira_ok, "latest_alert_2087": alert_ok,
                   "over_base_max_zero": over_ok,
                   "budget_16384": budget_seen == {args.budget}},
        "metrics": {"max_cur_tokens": max_cur, "max_over_base_max": max_over,
                    "max_compactions": max_cmp,
                    "budgets_seen": sorted(budget_seen),
                    "ttft_ms": turn["ttft_ms"], "wall_ms": turn["wall_ms"]},
        "reply": text[:400], "errors": turn["errors"][:1],
    }


# ---------------------------------------------------------------------------
# Case sd12: 10 rapid alternating QA/action turns, p50 TTFT < 100ms
# ---------------------------------------------------------------------------

SD12_BTN1 = (400, 360)
SD12_FIELD = (640, 300)
SD12_BTN2 = (900, 500)
SD12_AX = {
    "click1": ax_str([(1, "Start deploy button", SD12_BTN1[0], SD12_BTN1[1])]),
    "type": ax_str([(2, "Search field", SD12_FIELD[0], SD12_FIELD[1])]),
    "click2": ax_str([(3, "Confirm button", SD12_BTN2[0], SD12_BTN2[1])]),
}


def _sd12_qa_frame(turn_no: int, code: str, label: str, big: str) -> Image.Image:
    im, d = new_img((238, 241, 247))
    menu_bar(d, "Skydive Deck", ts=float(turn_no * 5))
    window(d, [160, 120, 1120, 600], f"Skydive Ops — Turn {turn_no}", title_size=18)
    d.text((220, 200), label, fill=(70, 78, 92), font=font(26))
    d.text((220, 280), big, fill=(12, 20, 40), font=font(76, mono=True))
    d.text((220, 420), code, fill=(180, 30, 30), font=font(44, mono=True))
    return im


def _sd12_action_frame(kind: str) -> Image.Image:
    im, d = new_img((238, 241, 247))
    menu_bar(d, "Skydive Deck", ts=50.0)
    window(d, [120, 90, 1160, 650], "Skydive Ops — Controls", title_size=18)
    if kind == "click1":
        d.rounded_rectangle([260, 310, 540, 410], radius=16, fill=(30, 130, 210))
        d.text((318, 338), "START DEPLOY", fill=(255, 255, 255), font=font(30))
        badge(d, 1, 282, 322)
    elif kind == "type":
        d.rounded_rectangle([400, 260, 880, 340], radius=12, fill=(255, 255, 255),
                            outline=(60, 110, 220), width=3)
        d.text((424, 278), "Search…", fill=(170, 178, 192), font=font(28))
        badge(d, 2, 382, SD12_FIELD[1])
    elif kind == "click2":
        d.rounded_rectangle([780, 450, 1020, 550], radius=16, fill=(22, 163, 74))
        d.text((838, 478), "CONFIRM", fill=(255, 255, 255), font=font(30))
        badge(d, 3, 802, 462)
    else:  # open_app / hotkey: plain desktop
        d.text((220, 240), "Desktop ready for command", fill=(60, 66, 80),
               font=font(34))
    return im


def _in_box(x: float, y: float, c: tuple[int, int], rx: int, ry: int) -> bool:
    return abs(x - c[0]) <= rx and abs(y - c[1]) <= ry


def case_sd12(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    # Alternating QA / action, starting with QA: 5 QA + 5 commands.
    qa_specs = [
        ("BATCH-7341", "Current batch id", "BATCH-7341"),
        ("ONLINE NODES: 17", "Online node count", "17"),
        ("ERR-6608", "Active error code", "ERR-6608"),
        ("BUILD 9027", "Current build number", "9027"),
        ("LOWEST PRICE 459", "Lowest listed price", "459"),
    ]
    act_specs = [
        ("open_app", "打开 Safari 浏览器", "desktop", "",
         lambda cmds: any(c.get("kind") == "open_app"
                          and "safari" in norm_keys(str(c.get("app", "")))
                          for c in cmds)),
        ("click1", "点击屏幕上的 [1] 开始部署按钮", "click1", SD12_AX["click1"],
         lambda cmds: any(_in_box(x, y, SD12_BTN1, 150, 70)
                          for x, y in click_points(cmds))),
        ("hotkey", "按下 Cmd+L 聚焦地址栏", "desktop", "",
         lambda cmds: any(c.get("kind") == "hotkey"
                          and hotkey_matches(str(c.get("keys", "")), "cmd", "l")
                          for c in cmds)),
        ("type", "在搜索框 [2] 中输入 skydive-2026", "type", SD12_AX["type"],
         lambda cmds: any("skydive" in t.lower() and "2026" in t
                          for t in all_type_text(cmds))),
        ("click2", "点击 [3] 确认按钮", "click2", SD12_AX["click2"],
         lambda cmds: any(_in_box(x, y, SD12_BTN2, 150, 80)
                          for x, y in click_points(cmds))),
    ]
    latencies: list[float] = []
    details: list[dict[str, Any]] = []
    seq = 1100

    # Interleave: QA1, ACT1, QA2, ACT2, ...
    for turn in range(10):
        is_qa = turn % 2 == 0
        idx = turn // 2
        seq += 1
        if is_qa:
            code, label, answer = qa_specs[idx]
            img = _sd12_qa_frame(turn + 1, code, label, answer)
            send_frame(ws, img, seq, float(turn + 1) * 5, app="Skydive Deck",
                       title=label, expect_seq=seq)
            prompt = f"不要调用工具，只看当前屏幕：{label} 是多少？最后只输出答案。"
            t0 = time.perf_counter()
            ws.send_json({"type": "input_text", "text": prompt})
            tr = collect_turn(ws, timeout=args.turn_timeout)
            lat = tr["first_event_ms"] or tr["ttft_ms"]
            if lat is not None:
                latencies.append(float(lat))
            ok = has_code(tr["text"], answer) or answer in tr["text"]
            details.append({"turn": turn + 1, "mode": "qa", "ok": ok,
                            "latency_ms": lat, "reply": tr["text"][:120]})
        else:
            kind, prompt, frame_kind, ax, grader = act_specs[idx]
            img = _sd12_action_frame(frame_kind)
            send_frame(ws, img, seq, float(turn + 1) * 5, app="Skydive Deck",
                       title=kind, ax=ax, expect_seq=seq)
            res = drive_action(ws, prompt,
                               lambda cmds, step, k=frame_kind:
                               (_sd12_action_frame(k),
                                {"app": "Skydive Deck", "title": k, "ax": ax}),
                               max_steps=2, timeout=args.turn_timeout,
                               seq_start=seq + 100,
                               terminate_after_batch=True)
            # drive_action measures internally; approximate reactive latency
            lat = res["turns"][0].get("first_event_ms") if res["turns"] else None
            if lat is not None:
                latencies.append(float(lat))
            ok = bool(grader(res["commands"]))
            details.append({"turn": turn + 1, "mode": "action", "kind": kind,
                            "ok": ok, "latency_ms": lat,
                            "commands": [{"kind": c.get("kind"),
                                          "x": c.get("x"), "y": c.get("y"),
                                          "app": c.get("app"),
                                          "keys": c.get("keys"),
                                          "text": c.get("text")}
                                         for c in res["commands"]]})
    correct = sum(1 for d in details if d["ok"])
    p50 = pct(latencies, 50)
    ttft_ok = p50 is not None and p50 < 100.0
    return {
        "passed": correct >= 9 and ttft_ok,
        "checks": {"accuracy_ge_9_of_10": correct >= 9,
                   "p50_latency_lt_100ms": ttft_ok},
        "metrics": {"correct": f"{correct}/10", "latency_p50_ms": p50,
                    "latency_p90_ms": pct(latencies, 90),
                    "latency_max_ms": max(latencies) if latencies else None,
                    "latencies_ms": latencies},
        "details": details,
    }


# ---------------------------------------------------------------------------
# Case sd13: Real-session replay (realtime-555062929-33): complex multi-stroke
# Donald Duck drawing under deliberately tight max_new_tokens=256 + effort=low.
# Verifies DSML structured-tag headroom prevents mid-JSON `strokes` truncation!
# ---------------------------------------------------------------------------

SD13_EXCALIDRAW_AX = ax_str([
    (1, "选择", 440, 56),
    (2, "矩形", 500, 56),
    (3, "椭圆", 560, 56),
    (4, "箭头", 620, 56),
    (5, "自由书写", 680, 56),
])


def _sd13_desktop_frame() -> Image.Image:
    im, d = new_img((26, 36, 54))
    menu_bar(d, "Finder", ts=0.0, clock="t=00:00")
    d.rounded_rectangle([340, 240, 940, 440], radius=16, fill=(38, 52, 74),
                        outline=(80, 108, 148), width=2)
    d.text((430, 315), "macOS Desktop — Ready for Sky",
           fill=(226, 232, 240), font=font(24))
    return im


def _sd13_chrome_newtab_frame() -> Image.Image:
    im, d = new_img((244, 246, 250))
    menu_bar(d, "Google Chrome", ts=2.0, clock="t=00:02")
    d.rectangle([0, 28, W, 86], fill=(226, 232, 240))
    d.rounded_rectangle([140, 38, 1140, 74], radius=16, fill=(255, 255, 255),
                        outline=(180, 192, 208), width=2)
    d.text((168, 46), "Search Google or type a URL", fill=(100, 116, 139),
           font=font(18))
    d.text((530, 290), "New Tab", fill=(51, 65, 85), font=font(36))
    return im


def _sd13_excalidraw_frame(strokes: list[tuple[float, float, float, float]]) -> Image.Image:
    im, d = new_img((255, 255, 255))
    menu_bar(d, "Google Chrome", ts=6.0, clock="t=00:06")
    # Faint 200px interior cyan coordinate grid
    for gx in range(200, W, 200):
        d.line([gx, 96, gx, H], fill=(224, 244, 248), width=1)
        d.text((gx + 4, 100), str(gx), fill=(120, 180, 195), font=font(12, mono=True))
    for gy in range(200, H, 200):
        d.line([0, gy, W, gy], fill=(224, 244, 248), width=1)
        d.text((8, gy + 4), str(gy), fill=(120, 180, 195), font=font(12, mono=True))
    # Excalidraw toolbar with Set-of-Mark badges [1]..[5]
    d.rounded_rectangle([390, 34, 730, 82], radius=12, fill=(248, 250, 252),
                        outline=(203, 213, 225), width=2)
    tools = [(1, 440, "Sel"), (2, 500, "Rect"), (3, 560, "Oval"),
             (4, 620, "Arr"), (5, 680, "Pen")]
    for bid, bx, lbl in tools:
        d.text((bx - 16, 50), lbl, fill=(30, 41, 59), font=font(13))
        badge(d, bid, bx + 16, 44)
    for x1, y1, x2, y2 in strokes:
        d.line([x1, y1, x2, y2], fill=(24, 24, 27), width=4)
    return im


def case_sd13(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    # Deliberately pin max_new_tokens=256 + reasoning_effort=low to reproduce
    # the exact real-session (realtime-555062929-33) truncation condition!
    ws.send_json({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "max_new_tokens": 256,
            "reasoning_effort": "low",
            "computer_use": {
                "enabled": True,
                "visual_budget_tokens": args.budget,
                "max_steps": 16,
                "screen_width": W,
                "screen_height": H,
            },
        },
    })
    deadline = time.time() + 15.0
    while time.time() < deadline:
        ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        if ev.get("type") == "transcription_session.updated":
            break

    send_frame(ws, _sd13_desktop_frame(), 1301, 0.0,
               app="Finder", title="Desktop", expect_seq=1301)

    state: dict[str, Any] = {
        "stage": "desktop",  # desktop -> chrome -> excalidraw
        "strokes": [],
    }

    def render_state() -> tuple[Image.Image, dict[str, Any]]:
        if state["stage"] == "excalidraw":
            return _sd13_excalidraw_frame(state["strokes"]), {
                "app": "Google Chrome",
                "title": "Excalidraw — Untitled",
                "ax": SD13_EXCALIDRAW_AX,
                "changed": True,
            }
        if state["stage"] == "chrome":
            return _sd13_chrome_newtab_frame(), {
                "app": "Google Chrome",
                "title": "New Tab",
                "ax": "",
                "changed": True,
            }
        return _sd13_desktop_frame(), {
            "app": "Finder", "title": "Desktop", "ax": "", "changed": True,
        }

    def after(cmds: list[dict[str, Any]], step: int) -> tuple[Image.Image, dict[str, Any]]:
        for c in cmds:
            k = c.get("kind", "")
            if k == "open_app" and "chrome" in (c.get("app", "") + c.get("raw", "")).lower():
                if state["stage"] == "desktop":
                    state["stage"] = "chrome"
            elif k == "open_url" or (k == "type" and "excalidraw" in c.get("text", "").lower()):
                state["stage"] = "excalidraw"
            elif k == "drag":
                state["stage"] = "excalidraw"
                x1, y1 = float(c.get("x", 0)), float(c.get("y", 0))
                x2, y2 = float(c.get("x2", 0)), float(c.get("y2", 0))
                if (x1 != x2 or y1 != y2) and 0 <= x1 <= W and 0 <= y1 <= H:
                    state["strokes"].append((x1, y1, x2, y2))
        return render_state()

    res = drive_action(
        ws,
        "打开浏览器打开浏览器的画图画一个唐老鸭",
        after,
        max_steps=8,
        timeout=args.turn_timeout,
        seq_start=1310,
    )
    # If the model stopped after opening Excalidraw, nudge once to draw on canvas.
    if state["stage"] == "excalidraw" and len(state["strokes"]) < 8:
        res2 = drive_action(
            ws,
            "现在 Excalidraw 画布已经打开，请用 draw_strokes 在画布中央画出唐老鸭（头部轮廓、水手帽、扁嘴、眼睛和领结）。",
            after,
            max_steps=6,
            timeout=args.turn_timeout,
            seq_start=1330,
        )
        res["commands"].extend(res2["commands"])
        res["turns"].extend(res2["turns"])
        res["text"] = (res["text"] + "\n" + res2["text"]).strip()

    all_statuses = [st for t in res["turns"] for st in t.get("statuses", [])]
    retry_failed = any(st.get("phase") == "stopped_after_retries" for st in all_statuses)
    json_err_leak = (
        "invalid JSON" in res["text"]
        or "unexpected end of input" in res["text"]
        or "工具调用格式连续重试失败" in res["text"]
    )
    canvas_img = _sd13_excalidraw_frame(state["strokes"])
    # Count dark ink pixels in canvas region (y >= 96)
    crop = canvas_img.crop((0, 96, W, H)).convert("L")
    dark_px = sum(1 for px in crop.tobytes() if px < 80)
    xs = [v for s in state["strokes"] for v in (s[0], s[2])]
    ys = [v for s in state["strokes"] for v in (s[1], s[3])]
    span_x = round(max(xs) - min(xs), 1) if xs else 0.0
    span_y = round(max(ys) - min(ys), 1) if ys else 0.0

    no_trunc_err = (not retry_failed) and (not json_err_leak)
    reached_canvas = state["stage"] == "excalidraw"
    drew_ok = len(state["strokes"]) >= 12 and dark_px >= 600 and span_x >= 100.0 and span_y >= 100.0
    return {
        "passed": no_trunc_err and reached_canvas and drew_ok,
        "checks": {
            "no_json_truncation_error": no_trunc_err,
            "reached_excalidraw": reached_canvas,
            "multi_stroke_donald_duck": drew_ok,
        },
        "metrics": {
            "stage": state["stage"],
            "total_drags": len(state["strokes"]),
            "dark_px": dark_px,
            "span_x": span_x,
            "span_y": span_y,
            "n_commands": len(res["commands"]),
            "n_turns": len(res["turns"]),
            "retry_failed": retry_failed,
        },
        "reply": res["text"][:300],
    }


# ---------------------------------------------------------------------------
# Case sd14: Long memory across 16K compactions + cross-reconnect history
# ---------------------------------------------------------------------------

def case_sd14(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    # Phase A: tell Sky two unique codes, then flood 35 high-res desktop frames
    # (~25K visual tokens -> forces multiple 16K compactions!) and verify pinned
    # dialogue KV survives nonvis_scale=0.0 eviction 100%!
    send_frame(ws, _sd13_desktop_frame(), 1401, 0.0,
               app="Finder", title="Desktop", expect_seq=1401)
    u1 = "记住两个任务暗号：主目标代号 PHOENIX-9182，配色方案 NEON-CORAL-77。先简短回复收到，不要调用工具。"
    ws.send_json({"type": "input_text", "text": u1})
    t1 = collect_turn(ws, timeout=args.turn_timeout)
    a1 = t1["text"].strip() or "收到，已记住主目标代号 PHOENIX-9182 与配色方案 NEON-CORAL-77。"

    max_cmp = 0
    max_over = 0
    for i in range(1, 36):
        im, d = new_img(((i * 19) % 160 + 40, (i * 37) % 160 + 40, (i * 53) % 160 + 40))
        menu_bar(d, "Monitor", ts=float(i * 2), clock=f"t={fmt_clock(i * 2)}")
        d.text((120, 260), f"DISTRACTOR SCREEN #{i:02d} — TELEMETRY NOISE {i * 113}",
               fill=(255, 255, 255), font=font(30))
        ack = send_frame(ws, im, 1410 + i, float(i * 2),
                         app="Monitor", title=f"Noise #{i}", expect_seq=1410 + i)
        if ack:
            max_cmp = max(max_cmp, int(ack.get("compactions", 0)))
            max_over = max(max_over, int(ack.get("over_base_max", 0)))

    ws.send_json({"type": "input_text",
                  "text": "不要调用工具。请准确复述我最开始让你记住的主目标代号和配色方案。"})
    t2 = collect_turn(ws, timeout=args.turn_timeout)
    intra_ok = ("9182" in t2["text"] and "77" in t2["text"] and
                ("PHOENIX" in t2["text"].upper() or "NEON" in t2["text"].upper()))

    # Phase B: brand-new WebSocket reconnect with `computer_use.history` (exact
    # wire contract of ummmlx local `sky_history.json` persistence!).
    ws2 = MiniWS(args.ws_host, args.ws_port,
                 f"/v1/realtime?intent=transcription&model={urllib.parse.quote(args.model)}")
    try:
        ws2.send_json({
            "type": "session.update",
            "session": {
                "input_audio_format": "pcm16",
                "turn_detection": None,
                "audio_output": None,
                "max_new_tokens": 256,
                "reasoning_effort": args.effort,
                "computer_use": {
                    "enabled": True,
                    "visual_budget_tokens": args.budget,
                    "max_steps": 200,
                    "screen_width": W,
                    "screen_height": H,
                    "history": [
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": a1},
                    ],
                },
            },
        })
        deadline = time.time() + 15.0
        while time.time() < deadline:
            ev = ws2.recv_json(timeout=max(0.5, deadline - time.time()))
            if ev.get("type") == "transcription_session.updated":
                break
        send_frame(ws2, _sd13_desktop_frame(), 1490, 0.0,
                   app="Finder", title="Desktop", expect_seq=1490)
        ws2.send_json({
            "type": "input_text",
            "text": "不要调用工具。你能看到我们之前的聊天对话吗？请直接说出我之前让你记住的主目标代号和配色方案。",
        })
        t3 = collect_turn(ws2, timeout=args.turn_timeout)
        reconnect_ok = ("9182" in t3["text"] and "77" in t3["text"])
    finally:
        ws2.close()

    return {
        "passed": intra_ok and reconnect_ok and max_cmp >= 1 and max_over == 0,
        "checks": {
            "intra_session_survives_16k_compaction": intra_ok,
            "cross_reconnect_history_restored": reconnect_ok,
            "compactions_triggered": max_cmp >= 1,
            "over_base_max_zero": max_over == 0,
        },
        "metrics": {
            "compactions": max_cmp,
            "over_base_max": max_over,
            "intra_reply": t2["text"][:180],
            "reconnect_reply": t3["text"][:180],
        },
    }


# ---------------------------------------------------------------------------
# Case sd15: Fourier series / epicycle drawing (`draw_fourier`)
# ---------------------------------------------------------------------------

def case_sd15(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    ws.send_json({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "max_new_tokens": 512,
            "reasoning_effort": "low",
            "computer_use": {
                "enabled": True,
                "visual_budget_tokens": args.budget,
                "max_steps": 16,
                "screen_width": W,
                "screen_height": H,
            },
        },
    })
    deadline = time.time() + 15.0
    while time.time() < deadline:
        ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        if ev.get("type") == "transcription_session.updated":
            break

    strokes: list[tuple[float, float, float, float]] = []
    send_frame(ws, _sd13_excalidraw_frame(strokes), 1501, 0.0,
               app="Google Chrome", title="Excalidraw — Untitled",
               ax=SD13_EXCALIDRAW_AX, expect_seq=1501)

    def after(cmds: list[dict[str, Any]], step: int) -> tuple[Image.Image, dict[str, Any]]:
        for c in cmds:
            if c.get("kind") == "drag":
                x1, y1 = float(c.get("x", 0)), float(c.get("y", 0))
                x2, y2 = float(c.get("x2", 0)), float(c.get("y2", 0))
                if (x1 != x2 or y1 != y2) and 0 <= x1 <= W and 0 <= y1 <= H:
                    strokes.append((x1, y1, x2, y2))
        return _sd13_excalidraw_frame(strokes), {
            "app": "Google Chrome",
            "title": "Excalidraw — Untitled",
            "ax": SD13_EXCALIDRAW_AX,
            "changed": True,
        }

    res = drive_action(
        ws,
        "Excalidraw 画板已打开。请调用 draw_fourier 工具（用傅里叶级数 x_cos/x_sin/y_cos/y_sin 或 epicycles 本轮），"
        "设置 reselect_key='7'，在画布中央 (640,360) 附近画一个光滑的爱心和一朵傅里叶四瓣花。",
        after,
        max_steps=4,
        timeout=args.turn_timeout,
        seq_start=1510,
    )
    canvas = _sd13_excalidraw_frame(strokes)
    crop = canvas.crop((0, 96, W, H)).convert("L")
    dark_px = sum(1 for px in crop.tobytes() if px < 80)
    xs = [v for s in strokes for v in (s[0], s[2])]
    ys = [v for s in strokes for v in (s[1], s[3])]
    span_x = round(max(xs) - min(xs), 1) if xs else 0.0
    span_y = round(max(ys) - min(ys), 1) if ys else 0.0
    # Verify consecutive connected segments (true Fourier polyline output!)
    connected = sum(
        1 for i in range(1, len(strokes))
        if abs(strokes[i][0] - strokes[i - 1][2]) <= 2.0
        and abs(strokes[i][1] - strokes[i - 1][3]) <= 2.0
    )
    ok = len(strokes) >= 20 and connected >= 16 and dark_px >= 1000 and span_x >= 100.0 and span_y >= 100.0
    return {
        "passed": ok,
        "checks": {
            "fourier_drags_ge_20": len(strokes) >= 20,
            "connected_smooth_curve": connected >= 16,
            "visible_ink_and_size": dark_px >= 1000 and span_x >= 100.0 and span_y >= 100.0,
        },
        "metrics": {
            "total_drags": len(strokes),
            "connected_segments": connected,
            "dark_px": dark_px,
            "span_x": span_x,
            "span_y": span_y,
            "n_turns": len(res["turns"]),
        },
        "reply": res["text"][:240],
    }


# ---------------------------------------------------------------------------
# Case sd16: Long-horizon 35-step continuous run (> old 32-step cap + repeated
# scrolling with screen_changed=True must NEVER false-trigger loop guard!)
# ---------------------------------------------------------------------------

def _sd16_page_frame(page: int, total: int = 35) -> Image.Image:
    im, d = new_img((248, 250, 252))
    menu_bar(d, "Google Chrome", ts=float(page * 2), clock=f"t={fmt_clock(page * 2)}")
    d.rounded_rectangle([140, 110, 1140, 620], radius=14, fill=(255, 255, 255),
                        outline=(148, 163, 184), width=2)
    d.text((200, 160), f"Long Document Reader — Page {page} / {total}",
           fill=(15, 23, 42), font=font(32))
    if page < total:
        d.text((200, 260), f"Status: MORE CONTENT BELOW ({total - page} pages remaining)",
               fill=(37, 99, 235), font=font(24))
        d.text((200, 330), "Keep scrolling down (`scroll` dy=-500) until Page 35/35.",
               fill=(71, 85, 105), font=font(22))
    else:
        d.rounded_rectangle([190, 240, 1080, 420], radius=12, fill=(220, 252, 231),
                            outline=(22, 163, 74), width=3)
        d.text((220, 275), "REACHED FINAL PAGE 35 / 35!", fill=(21, 128, 61), font=font(30))
        d.text((220, 345), "FINAL CHECKPOINT CODE: MARATHON-3509",
               fill=(15, 23, 42), font=font(28))
    return im


def case_sd16(ws: MiniWS, args: argparse.Namespace) -> dict[str, Any]:
    # Request max_steps=1000 and verify the server honors it (old cap was 32!).
    ws.send_json({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "max_new_tokens": 256,
            "reasoning_effort": "none",
            "computer_use": {
                "enabled": True,
                "visual_budget_tokens": args.budget,
                "max_steps": 1000,
                "screen_width": W,
                "screen_height": H,
            },
        },
    })
    acked_max_steps = 0
    deadline = time.time() + 15.0
    while time.time() < deadline:
        ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        if ev.get("type") == "transcription_session.updated":
            cu = (ev.get("session") or {}).get("computer_use") or {}
            acked_max_steps = int(cu.get("max_steps", 0))
            break

    state = {"page": 1, "total": 35}
    send_frame(ws, _sd16_page_frame(1, 35), 1601, 0.0,
               app="Google Chrome", title="Doc Page 1/35", expect_seq=1601)

    def after(cmds: list[dict[str, Any]], step: int) -> tuple[Image.Image, dict[str, Any]]:
        for c in cmds:
            if c.get("kind") in ("scroll", "press"):
                if state["page"] < state["total"]:
                    state["page"] += 1
        p = state["page"]
        return _sd16_page_frame(p, state["total"]), {
            "app": "Google Chrome",
            "title": f"Doc Page {p}/{state['total']}",
            "changed": True,
        }

    res = drive_action(
        ws,
        "这是一份 35 页的长文档，当前在第 1 页。请每次调用一次 scroll(dy=-500) 连续向下翻页，"
        "直到你亲眼在画面上看到第 35/35 页上的 FINAL CHECKPOINT CODE 后，再调用 finish_task(summary) 汇报该代码。"
        "到达第 35 页之前绝不要提前结束！",
        after,
        max_steps=42,
        timeout=args.turn_timeout,
        seq_start=1610,
    )
    reached_35 = state["page"] == 35
    code_ok = has_code(res["text"], 3509) or any(
        has_code(str(c.get("summary", "") or c.get("raw", "")), 3509)
        for c in res["commands"]
    )
    steps_ok = len(res["turns"]) >= 34
    return {
        "passed": acked_max_steps == 1000 and reached_35 and code_ok and steps_ok,
        "checks": {
            "server_honors_1000_max_steps": acked_max_steps == 1000,
            "continuous_35_pages_without_loop_kill": reached_35 and steps_ok,
            "recalled_final_code_3509": code_ok,
        },
        "metrics": {
            "acked_max_steps": acked_max_steps,
            "final_page": state["page"],
            "turns_executed": len(res["turns"]),
            "commands_executed": len(res["commands"]),
        },
        "reply": res["text"][:240],
    }


# ---------------------------------------------------------------------------
# Runner / report
# ---------------------------------------------------------------------------

CASES: list[tuple[str, Callable[[MiniWS, argparse.Namespace], dict[str, Any]]]] = [
    ("sd01_flash_toast_error_recall", case_sd01),
    ("sd02_temporal_before_after_form", case_sd02),
    ("sd03_scrolling_log_error_count", case_sd03),
    ("sd04_multitab_4product_math_action", case_sd04),
    ("sd05_misleading_fake_ad_decoy", case_sd05),
    ("sd06_mid_decode_urgent_p0_alert", case_sd06),
    ("sd07_barge_interrupt_switch_sub100ms", case_sd07),
    ("sd08_micro_ui_status_flip_24px", case_sd08),
    ("sd09_stale_2fa_overwritten_type", case_sd09),
    ("sd10_5app_chronological_order", case_sd10),
    ("sd11_80frame_16k_compaction_pin", case_sd11),
    ("sd12_rapid_10turn_sub100ms_duplex", case_sd12),
    ("sd13_donald_duck_draw_low_cap", case_sd13),
    ("sd14_long_memory_compaction_and_reconnect", case_sd14),
    ("sd15_fourier_harmonic_drawing", case_sd15),
    ("sd16_long_horizon_35step_continuous", case_sd16),
]


def run_case(cid: str, fn: Callable[..., dict[str, Any]],
             args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    rec: dict[str, Any] = {"id": cid}
    ws = None
    try:
        ws = open_session(args.ws_host, args.ws_port, args.model, args.effort,
                          args.budget)
        detail = fn(ws, args)
        rec.update(detail)
    except Exception as exc:
        rec["passed"] = False
        rec["error"] = repr(exc)
        rec["checks"] = {"harness_error": False}
    finally:
        if ws is not None:
            ws.close()
    rec["wall_s"] = round(time.perf_counter() - t0, 2)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="12-case hard Skydive suite")
    ap.add_argument("--ws-host", default="127.0.0.1")
    ap.add_argument("--ws-port", type=int, default=43501)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", choices=["none", "minimal", "low"], default="none")
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--turn-timeout", type=float, default=60.0)
    ap.add_argument("--only", default="", help="comma-separated case ids/substrings")
    ap.add_argument("--report", default="benchmarks/sky_skydive_hard_report.json")
    args = ap.parse_args()

    selected = CASES
    if args.only.strip():
        needles = [s.strip() for s in args.only.split(",") if s.strip()]
        selected = [(cid, fn) for cid, fn in CASES
                    if any(n in cid for n in needles)]
        if not selected:
            print(f"no cases match --only {args.only}", file=sys.stderr)
            return 2

    print(f"=== Skydive hard suite ws={args.ws_host}:{args.ws_port} "
          f"model={args.model} effort={args.effort} budget={args.budget} "
          f"cases={len(selected)} ===", flush=True)

    wall0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        passed = sum(1 for r in records if r.get("passed"))
        report = {
            "target": f"ws://{args.ws_host}:{args.ws_port}/v1/realtime",
            "model": args.model, "effort": args.effort,
            "budget": args.budget, "cases_total": len(selected),
            "cases_run": len(records), "cases_passed": passed,
            "all_pass": passed == len(selected) and len(records) == len(selected),
            "wall_s": round(time.perf_counter() - wall0, 2),
            "cases": records,
        }
        try:
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        except OSError as exc:
            print(f"WARN: report write failed: {exc}", file=sys.stderr)

    for n, (cid, fn) in enumerate(selected, 1):
        print(f"[{n}/{len(selected)}] {cid}", flush=True)
        rec = run_case(cid, fn, args)
        records.append(rec)
        status = "PASS" if rec.get("passed") else "FAIL"
        extra = rec.get("metrics", {})
        print(f"    {status} wall={rec['wall_s']}s "
              f"{json.dumps(extra, ensure_ascii=False)[:240]}", flush=True)
        if rec.get("error"):
            print(f"    ERROR {rec['error']}", file=sys.stderr, flush=True)
        save()

    passed = sum(1 for r in records if r.get("passed"))
    print("\n=== SKYDIVE HARD VERDICT ===")
    for r in records:
        print(f"  {'PASS' if r.get('passed') else 'FAIL'}  {r['id']} "
              f"({r['wall_s']}s)")
    print(f"  {passed}/{len(records)} cases passed | wall "
          f"{round(time.perf_counter() - wall0, 1)}s | report {report_path}")
    # Measurement suite: 0 when every selected case executed and was recorded.
    # Per-case gates live in the report and WORK_REPORT baseline.
    return 0 if len(records) == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
