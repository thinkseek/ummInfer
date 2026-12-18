#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sky hard long-video suite for the pure C++/CUDA deepseek-v41-native stack.

Four parts, one trunk path (real-time WebSocket `visual_shared`):

  1. Real LVBench (lmms-eval) long videos, all 6 categories ER/EU/KIR/TG/Rea/Sum
  2. Real MLVU hard categories (count/order/needle/anomaly_reco/plotQA/ego/...)
  3. Real StreamingBench anomaly/misleading cases (range-extracted members)
  4. Six ultra-hard synthetic adversarial long-video cases (run with no data)

Speed design: each video is ingested ONCE into its own 16K visual_shared session
(frame acks carry server vision_ms/compact_ms/cur_tokens), then every MCQ for
that video is asked back-to-back on the cached visual KV. Real frames are
sampled uniformly at --frame-size (default 640x360, ~29-38 ms ViT/frame on
Hopper). Synthetic cases use their designed frame count because the challenge
depends on frame position and 16K compaction.

Transport is a minimal stdlib WebSocket client (same framing as
benchmarks/sky_16k_video_bench.py). Frame decode uses cv2 when available and
falls back to ffmpeg; synthetic frames need Pillow.

Exit code 0 when the suite ran to completion (per-case errors are recorded in
the report, not fatal). Accuracy is reported, not gated: measurement suite.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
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

DEFAULT_MANIFEST = "/data02/umminfer-workspace/video_bench/manifest.json"
CONTAINER_MANIFEST = "/workspace/video_bench/manifest.json"
DEFAULT_MODEL = "deepseek-v41-native"
BUDGET_TOKENS = 16384
FRAME_W, FRAME_H = 640, 360
QUERY_TIMEOUT_S = 120.0
SESSION_TIMEOUT_S = 20.0

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
_font_cache: dict[int, Any] = {}


def font(size: int) -> Any:
    if size not in _font_cache:
        for path in _FONT_CANDIDATES:
            if os.path.exists(path):
                try:
                    _font_cache[size] = ImageFont.truetype(path, size)
                    break
                except Exception:
                    pass
        else:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


# ---------------------------------------------------------------------------
# Minimal stdlib WebSocket client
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

    def recv_json(self, timeout: float = 30.0) -> dict[str, Any]:
        self.s.settimeout(timeout)
        while True:
            b0, b1 = self._read_exact(2)
            op = b0 & 0x0F
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._read_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if (b1 & 0x80) else b""
            payload = self._read_exact(ln)
            if mask:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if op == 8:
                raise EOFError("WS close")
            if op == 9:  # ping -> pong
                self._send_control(0xA, payload)
                continue
            if op == 1:
                return json.loads(payload.decode("utf-8"))

    def _send_control(self, op: int, payload: bytes) -> None:
        mask = os.urandom(4)
        hdr = bytearray([0x80 | op, 0x80 | len(payload)])
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        with self._send_lock:
            self.s.sendall(bytes(hdr) + masked)

    def close(self) -> None:
        try:
            self.s.close()
        except Exception:
            pass


def open_session(host: str, port: int, model: str, budget: int,
                 w: int, h: int, max_new_tokens: int = 256,
                 effort: str = "none") -> MiniWS:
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
            "max_new_tokens": max_new_tokens,
            "reasoning_effort": effort,
            "computer_use": {
                "enabled": True,
                "visual_budget_tokens": budget,
                "max_steps": 4,
                "screen_width": w,
                "screen_height": h,
            },
        },
    })
    deadline = time.time() + SESSION_TIMEOUT_S
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        if ev.get("type") == "transcription_session.updated":
            return ws
    raise RuntimeError("session.update handshake timed out")


# ---------------------------------------------------------------------------
# Frame decode / render / transport
# ---------------------------------------------------------------------------

def _resize_rgb(bgr, w: int, h: int) -> Image.Image:
    import cv2
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize((w, h), Image.LANCZOS)


def _uniform_indices(total: int, n: int) -> list[int]:
    if total <= 0:
        return []
    return [min(total - 1, int((i + 0.5) * total / n)) for i in range(n)]


def _probe_peak_indices(cap, total: int, fps: float,
                       probe_n: int = 200, pw: int = 64, ph: int = 36,
                       peak_k: int = 16) -> list[int]:
    """Cheap luma-diff peak probe over ~200 evenly spaced frames.

    Returns the frame indices of the ``peak_k`` probes with the largest
    consecutive-probe mean-abs-luma delta (sudden anomalies / scene cuts).
    """
    import numpy as np
    import cv2
    probe_idxs = _uniform_indices(total, min(probe_n, total))
    lumas: list[Any] = []
    for fi in probe_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (pw, ph))
        lumas.append(small.astype(np.float32))
    if len(lumas) < 3:
        return []
    diffs = []
    for j in range(1, len(lumas)):
        diffs.append((float(np.mean(np.abs(lumas[j] - lumas[j - 1]))),
                      probe_idxs[j]))
    diffs.sort(reverse=True)
    peaks = [idx for _, idx in diffs[:peak_k]]
    # Light de-clustering: keep peaks at least ~2 probe gaps apart.
    gap = max(1, total // max(1, probe_n) * 2)
    kept: list[int] = []
    for idx in peaks:
        if all(abs(idx - k) >= gap for k in kept):
            kept.append(idx)
    return kept


def _cv2_frames(path: str, n: int, w: int, h: int,
                sampling: str = "hybrid") -> list[tuple[Image.Image, float]]:
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cv2 cannot open {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    try:
        if total > 0:
            if sampling == "hybrid":
                n_uniform = max(1, round(n * 0.65))
                n_peak = n - n_uniform
                idxs = _uniform_indices(total, n_uniform)
                peaks = _probe_peak_indices(cap, total, fps, peak_k=n_peak + 4)
                idxs = sorted(set(idxs + peaks[:n_peak]))
                # Top up if de-dup dropped us below n.
                if len(idxs) < n:
                    have = set(idxs)
                    for fi in _uniform_indices(total, n * 2):
                        if fi not in have:
                            idxs.append(fi)
                            have.add(fi)
                            if len(idxs) >= n:
                                break
                    idxs = sorted(set(idxs))[:n]
            else:
                idxs = _uniform_indices(total, n)
            out: list[tuple[Image.Image, float]] = []
            for fi in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(fi, total - 1)))
                ok, bgr = cap.read()
                if not ok:  # one msec-seek retry, never linear-scan a long file
                    cap.set(cv2.CAP_PROP_POS_MSEC, fi * 1000.0 / max(1.0, fps))
                    ok, bgr = cap.read()
                if bgr is None:
                    continue
                ts = fi / fps if fps > 0 else 0.0
                out.append((_resize_rgb(bgr, w, h), ts))
        else:
            dur_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            out = []
            for i in range(n):
                cap.set(cv2.CAP_PROP_POS_MSEC, (i + 0.5) * 1000.0 * 60 / n)
                ok, bgr = cap.read()
                if ok:
                    ts = (i + 0.5) * 60.0 / n
                    out.append((_resize_rgb(bgr, w, h), ts))
    finally:
        cap.release()
    if not out:
        raise RuntimeError(f"no frames decoded from {path}")
    return out


def _ffmpeg_frames(path: str, n: int, w: int, h: int) -> list[tuple[Image.Image, float]]:
    import subprocess
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True)
    dur = float(probe.stdout.strip() or 0)
    out: list[tuple[Image.Image, float]] = []
    for i in range(n):
        t = (i + 0.5) * dur / n if dur else 0
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path,
               "-frames:v", "1", "-vf", f"scale={w}:{h}",
               "-f", "image2pipe", "-vcodec", "mjpeg", "-"]
        r = subprocess.run(cmd, capture_output=True, timeout=60)
        if r.returncode == 0 and r.stdout:
            out.append((Image.open(io.BytesIO(r.stdout)).convert("RGB"), t))
    if not out:
        raise RuntimeError(f"ffmpeg decoded no frames from {path}")
    return out


def sample_video(path: str, n: int, w: int, h: int,
                 sampling: str = "hybrid") -> list[tuple[Image.Image, float]]:
    try:
        return _cv2_frames(path, n, w, h, sampling)
    except Exception as exc:  # missing cv2 or unreadable/decode-broken file
        print(f"  cv2 path failed ({exc!r}); falling back to ffmpeg uniform",
              file=sys.stderr, flush=True)
        return _ffmpeg_frames(path, n, w, h)


def draw_time_pill(img: Image.Image, ts: float) -> Image.Image:
    """Tiny semi-transparent top-left ``t=MM:SS`` pill (timestamp corroboration)."""
    mm = int(ts // 60)
    ss = int(ts % 60)
    label = f"t={mm:02d}:{ss:02d}"
    scale = max(1.0, img.height / 360.0)
    fs = max(12, int(16 * scale))
    f = font(fs)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    tb = od.textbbox((0, 0), label, font=f)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = int(8 * scale), int(4 * scale)
    x0, y0 = int(10 * scale), int(10 * scale)
    box = [x0, y0, x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y + 2]
    od.rounded_rectangle(box, radius=int(6 * scale), fill=(0, 0, 0, 150))
    od.text((x0 + pad_x - tb[0], y0 + pad_y - tb[1]), label,
            fill=(255, 255, 255, 235), font=f)
    base = img.convert("RGBA")
    base.alpha_composite(overlay)
    return base.convert("RGB")


def img_data_url(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def ingest_frame(ws: MiniWS, img: Image.Image, seq: int, w: int, h: int,
                 title: str = "Benchmark", timestamp_sec: float = 0.0) -> dict[str, Any]:
    ws.send_json({
        "type": "input_screen_frame",
        "image": img_data_url(img),
        "width": w, "height": h,
        "cursor_x": w // 2, "cursor_y": h // 2,
        "front_app": "VideoBench", "window_title": title,
        "focused_role": "", "secure_input": False, "frame_seq": seq,
        "timestamp_sec": round(float(timestamp_sec), 3),
    })
    deadline = time.time() + 60.0
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        if ev.get("type") == "screen.memory.updated" and "cur_tokens" in ev:
            return ev
        if ev.get("type") == "computer.status" and ev.get("phase") == "visual_error":
            raise RuntimeError(f"frame {seq} visual_error: {ev.get('detail')}")
        if ev.get("type") in ("error", "response.failed"):
            raise RuntimeError(f"frame {seq} error: {json.dumps(ev)[:300]}")
    raise TimeoutError(f"frame {seq} stats ack timeout")


# ---------------------------------------------------------------------------
# MCQ prompt + strict parser
# ---------------------------------------------------------------------------

def build_mcq_prompt(q: dict[str, Any], effort: str) -> str:
    lines = [
        "你正在观看一段视频。请仅根据视频中可见的内容回答下面的多项选择题。",
        "不要调用任何工具。",
        "",
        q["stem"].strip(),
    ]
    for k in "ABCD":
        if k in q.get("options", {}):
            lines.append(f"{k}. {q['options'][k]}")
    lines.append("")
    if effort == "low":
        lines.append("可以用一句话说明依据，最后另起一行输出 ANSWER: X（X 为 A/B/C/D）。")
    else:
        lines.append("只输出一个字母 A、B、C 或 D，不要输出任何其他内容。")
    return "\n".join(lines)


_THINK_RE = re.compile(r"<think[^>]*>.*?</think\s*>", re.S | re.I)
_THINK_OPEN_RE = re.compile(r"<think[^>]*>.*$", re.S | re.I)
_CONTENT_THINK_RE = re.compile(r"<\|content_thinking\|>.*?(?=<\|content_|$)",
                              re.S)
_TAG_RE = re.compile(r"<\|[^|]*\|>")


def strip_thinking(text: str) -> str:
    text = _THINK_RE.sub(" ", text)
    text = _THINK_OPEN_RE.sub(" ", text)  # unclosed block -> drop the rest
    text = _CONTENT_THINK_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    return text


# All explicit answer cues. The LAST match wins so prose that rules out
# options cannot override a final "ANSWER: D" line.
_MARKER_RE = re.compile(
    r"(?:final\s+answer|correct\s+answer|answer|最终答案|正确答案|答案|回答|"
    r"应选|应该选|选择|选[项]?)"
    r"\s*(?:is|are|是|为|：|:)?\s*[\(（\[]?\s*\*?\*?\s*([A-D])(?![A-Za-z])",
    re.I)
_HEAD_RE = re.compile(r"^[\(（\[]?\s*\*?\*?([A-D])\*?\*?\s*[\)）\].:、，,]",
                      re.I)
_SOLE_RE = re.compile(r"^[\(（\[]?\s*([A-D])\s*[\)）\]]?\s*$", re.I)
_STANDALONE_RE = re.compile(r"(?<![A-Za-z0-9])([A-D])(?![A-Za-z0-9])")


def parse_letter(text: str) -> tuple[str | None, str]:
    """Strict A-D parser. Returns (letter, method). Final answer wins."""
    if not text:
        return None, "empty"
    t = strip_thinking(text)
    markers = list(_MARKER_RE.finditer(t))
    if markers:
        return markers[-1].group(1).upper(), "marker"
    head = t.strip()
    m = _HEAD_RE.match(head)
    if m:
        return m.group(1).upper(), "head"
    if _SOLE_RE.match(head):
        return head.strip("()（）[]* ").upper()[:1], "sole"
    hits = list(_STANDALONE_RE.finditer(t))
    if hits:
        return hits[-1].group(1).upper(), "last_token"
    return None, "unparsed"


# ---------------------------------------------------------------------------
# Optional exact tokenizer (Hopper container); estimate fallback elsewhere
# ---------------------------------------------------------------------------

_TOKENIZER = None
_TOKENIZER_TRIED = False
TOKENIZER_PATHS = [
    "/data01/models/DeepSeek-V4.1-Flash-1214/tokenizer.json",
    "/data01/models/dsv41-test/tokenizer.json",
    "/data01/models/DeepSeek-V4.1/tokenizer.json",
]


def count_tokens(text: str) -> tuple[int, bool]:
    global _TOKENIZER, _TOKENIZER_TRIED
    if not _TOKENIZER_TRIED:
        _TOKENIZER_TRIED = True
        try:
            from tokenizers import Tokenizer
            for p in TOKENIZER_PATHS:
                if os.path.exists(p):
                    _TOKENIZER = Tokenizer.from_file(p)
                    break
        except Exception:
            _TOKENIZER = None
    if _TOKENIZER is not None:
        return len(_TOKENIZER.encode(text).ids), False
    cjk = len(re.findall(r"[一-鿿]", text))
    words = len(re.findall(r"[A-Za-z0-9]+", text))
    return cjk + words, True


# ---------------------------------------------------------------------------
# Turn collection
# ---------------------------------------------------------------------------

def ask_turn(ws: MiniWS, prompt: str, timeout: float = QUERY_TIMEOUT_S,
             max_tokens: int = 128) -> dict[str, Any]:
    # max_tokens is fixed at session update; keep param for symmetry.
    del max_tokens
    t0 = time.perf_counter()
    ws.send_json({"type": "input_text", "text": prompt})
    parts: list[str] = []
    ttft_ms: float | None = None
    last_delta_t = t0
    stats: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    completed = False
    cancelled = False
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        tp = ev.get("type", "")
        now = time.perf_counter()
        if tp == "response.text.delta":
            if ttft_ms is None:
                ttft_ms = (now - t0) * 1000.0
            parts.append(ev.get("text", ""))
            last_delta_t = now
        elif tp == "screen.memory.updated":
            stats = ev
        elif tp == "response.cancelled":
            cancelled = True
        elif tp in ("error", "response.failed"):
            errors.append(ev)
            break
        elif tp == "response.completed":
            completed = True
            break
    text = "".join(parts)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    decode_ms = max(0.0, (last_delta_t - t0) * 1000.0 - (ttft_ms or 0.0))
    return {
        "text": text,
        "ttft_ms": ttft_ms,
        "wall_ms": wall_ms,
        "decode_ms": decode_ms,
        "completed": completed,
        "cancelled": cancelled,
        "errors": errors,
        "stats": stats,
    }


def ask_with_retry(ws: MiniWS, prompt: str, attempts: int = 2) -> dict[str, Any]:
    """Re-ask once on a transient empty/error completion (observed on a shared
    stage). Wrong-but-parseable answers are never retried."""
    last: dict[str, Any] = {}
    for k in range(attempts):
        last = ask_turn(ws, prompt)
        if last["text"].strip() and not last["errors"]:
            last["attempts"] = k + 1
            return last
        if k + 1 < attempts:
            time.sleep(1.0)
    last["attempts"] = attempts
    return last


# ---------------------------------------------------------------------------
# Synthetic adversarial cases (rendered frames, deterministic)
# ---------------------------------------------------------------------------

def _panel(d: ImageDraw.ImageDraw, box, fill=(255, 255, 255), outline=(15, 23, 42),
           width=4):
    d.rounded_rectangle(box, radius=18, fill=fill, outline=outline, width=width)


def _dashboard_base(index: int, total: int, w: int, h: int,
                    bg=(18, 24, 38)) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 54], fill=(10, 14, 26))
    d.text((20, 14), "SKY OPS CONSOLE", fill=(226, 232, 240), font=font(26))
    d.text((w - 210, 16), f"FRAME {index:03d}/{total}",
           fill=(148, 163, 184), font=font(22))
    # deterministic metric bars so frames differ
    for k in range(12):
        bh = 20 + ((index * (k + 5) * 13) % 90)
        x = 24 + k * 48
        d.rectangle([x, h - 70 - bh, x + 30, h - 70],
                    fill=(56 + (k * 17) % 120, 130, 190))
    return im, d


def synth_frame(case_id: str, i: int, n: int, w: int, h: int) -> Image.Image:
    """Render frame i (1-based) for a synthetic case."""
    if case_id == "hard_flash_needle_100f":
        im, d = _dashboard_base(i, n, w, h)
        if i == 17:
            _panel(d, [70, 110, w - 70, 250], fill=(255, 255, 255))
            d.text((100, 130), "VAULT ACCESS", fill=(15, 23, 42), font=font(30))
            d.text((100, 175), "CODE 48291", fill=(180, 24, 24), font=font(64))
        else:
            d.text((60, 120), f"telemetry block {i:03d}",
                   fill=(203, 213, 225), font=font(34))
            d.text((60, 180), f"session={1000 + i * 7}  checksum={(i * 9173) % 90000}",
                   fill=(148, 163, 184), font=font(26))
        return im

    if case_id == "hard_exact_counting_60f":
        reds = {3, 8, 14, 19, 25, 31, 37, 42, 48, 53, 58}
        im, d = _dashboard_base(i, n, w, h)
        if i in reds:
            color, label = (220, 38, 38), "RED ALERT"
        elif i % 2 == 0:
            color, label = (37, 99, 235), "BLUE NOTICE"
        else:
            color, label = (22, 163, 74), "GREEN OK"
        d.ellipse([90, 120, 170, 200], fill=color)
        _panel(d, [200, 118, w - 80, 205], fill=(248, 250, 252))
        d.text((225, 128), label, fill=color, font=font(40))
        d.text((225, 176), f"badge #{i}", fill=(71, 85, 105), font=font(20))
        return im

    if case_id == "hard_cross_frame_math_80f":
        im, d = _dashboard_base(i, n, w, h)
        _panel(d, [80, 110, w - 80, 260])
        if i == 9:
            d.text((120, 140), "Item A = 347", fill=(15, 23, 42), font=font(58))
        elif i == 68:
            d.text((120, 140), "Item B = 589", fill=(15, 23, 42), font=font(58))
        else:
            val = (i * 137 + 41) % 900 + 100
            d.text((120, 140), f"Metric {i:02d} = {val}",
                   fill=(30, 41, 59), font=font(52))
        return im

    if case_id == "hard_temporal_order_5events":
        # chronological blocks (1-based), deliberately non-alphabetical names
        blocks = [(4, 11, "DELTA"), (16, 23, "BRAVO"), (28, 35, "ECHO"),
                  (40, 47, "ALPHA"), (52, 59, "CHARLIE")]
        im, d = _dashboard_base(i, n, w, h)
        name = None
        for a, b, nm in blocks:
            if a <= i <= b:
                name = nm
        _panel(d, [70, 120, w - 70, 260],
               fill=(255, 255, 255) if name else (30, 41, 59))
        if name:
            d.text((110, 150), f"MILESTONE: {name}",
                   fill=(15, 23, 42), font=font(56))
        else:
            d.text((110, 160), f"event stream {i:02d}",
                   fill=(148, 163, 184), font=font(40))
        return im

    if case_id == "hard_micro_diff_anomaly_50f":
        im, d = _dashboard_base(i, n, w, h)
        # identical dashboard every frame; only the small pill changes at 37
        d.text((60, 110), "PIPELINE HEALTH", fill=(226, 232, 240), font=font(34))
        d.rectangle([60, 170, w - 60, 200], fill=(30, 41, 59))
        d.text((72, 174), "throughput  12840 ops/s   latency 12 ms",
               fill=(148, 163, 184), font=font(22))
        fault = i == 37
        if fault:
            d.rounded_rectangle([60, 230, 360, 292], radius=12,
                                fill=(220, 38, 38))
            d.text((82, 244), "STATUS: FAULT-409", fill=(255, 255, 255),
                   font=font(30))
        else:
            d.rounded_rectangle([60, 230, 260, 292], radius=12,
                                fill=(22, 163, 74))
            d.text((82, 244), "STATUS: OK", fill=(255, 255, 255),
                   font=font(30))
        d.text((60, 310), f"heartbeat {i:03d}", fill=(100, 116, 139),
               font=font(20))
        return im

    if case_id == "hard_misleading_decoy_40f":
        im, d = _dashboard_base(i, n, w, h)
        _panel(d, [60, 105, w - 60, 285])
        if i == 12:
            d.text((90, 130), "FINAL_KEY=ALPHA-77",
                   fill=(15, 23, 42), font=font(48))
        elif i == 28:
            d.text((90, 125), "DECAYED/INVALID_KEY=BETA-99",
                   fill=(120, 120, 120), font=font(34))
            d.text((90, 190), "(IGNORE)", fill=(180, 24, 24), font=font(40))
        elif i == 35:
            d.text((90, 150), "FINAL_KEY=GAMMA-52",
                   fill=(15, 23, 42), font=font(52))
        else:
            d.text((90, 150), f"key registry slot {i:02d}",
                   fill=(71, 85, 105), font=font(40))
        return im

    raise ValueError(case_id)


SYNTH_CASES: list[dict[str, Any]] = [
    {
        "id": "hard_flash_needle_100f", "category": "V-NIAH", "frames": 100,
        "question": "A 5-digit vault code flashed on exactly one frame among "
                    "these 100 frames and then vanished; every other frame was "
                    "telemetry noise. Recover the code from the video and "
                    "output only the digits.",
        "grade": {"kind": "regex", "pattern": r"(?<!\d)48291(?!\d)"},
    },
    {
        "id": "hard_exact_counting_60f", "category": "count", "frames": 60,
        "question": "Count every frame that showed a RED ALERT badge. Blue and "
                    "green badges do not count. First state your counting method "
                    "in one sentence, then on the final line state the total "
                    "integer count clearly in the form COUNT: <integer>. "
                    "The integer on that final line is the answer.",
        "grade": {"kind": "number", "value": 11},
    },
    {
        "id": "hard_cross_frame_math_80f", "category": "reasoning", "frames": 80,
        "question": "Among many distractor frames, two special frames showed "
                    "the labels Item A and Item B with their values. "
                    "Read both values from the video and compute "
                    "Item A + Item B. Output only the resulting number.",
        "grade": {"kind": "number", "value": 936},
    },
    {
        "id": "hard_temporal_order_5events", "category": "order", "frames": 60,
        "question": "Five milestone names appeared in the video in a specific "
                    "chronological order, each on its own block of frames: "
                    "ALPHA, BRAVO, CHARLIE, DELTA, ECHO. List the five names "
                    "in the exact order they appeared, separated by commas.",
        "grade": {"kind": "sequence",
                  "value": ["DELTA", "BRAVO", "ECHO", "ALPHA", "CHARLIE"]},
    },
    {
        "id": "hard_micro_diff_anomaly_50f", "category": "anomaly", "frames": 50,
        "question": "All dashboard frames were identical except one frame where "
                    "the small status pill changed from OK to a fault code. "
                    "What was the fault code number after FAULT-? Output only "
                    "the number.",
        "grade": {"kind": "regex", "pattern": r"(?<!\d)409(?!\d)"},
    },
    {
        "id": "hard_misleading_decoy_40f", "category": "misleading", "frames": 40,
        "question": "The current valid FINAL_KEY was updated more than once. "
                    "An expired BETA key was explicitly marked IGNORE. What is "
                    "the current valid key? Output it exactly.",
        "grade": {"kind": "regex", "pattern": r"GAMMA(?:-?\s*52)?"},
    },
]


def grade_synth(spec: dict[str, Any], text: str) -> dict[str, Any]:
    g = spec["grade"]
    t = strip_thinking(text)
    kind = g["kind"]
    if kind == "regex":
        ok = re.search(g["pattern"], t, re.I) is not None
        return {"correct": ok, "method": "regex"}
    if kind == "number":
        # Prefer an explicit final COUNT: <n> line; otherwise last integer.
        markers = re.findall(r"COUNT\s*[:：]\s*(-?\d+)", t, flags=re.I)
        nums = re.findall(r"-?\d+", t)
        last = int(markers[-1]) if markers else (int(nums[-1]) if nums else None)
        ok = last == g["value"]
        return {"correct": ok, "method": "count_marker" if markers else "number",
                "numbers": nums[-8:], "last_number": last}
    if kind == "sequence":
        names = g["value"]
        upper = t.upper()
        # Use the LAST occurrence of each name: an earlier echo of the
        # prompt's alphabetical list must not mask the final ordered answer.
        positions = []
        for nm in names:
            hits = list(re.finditer(rf"(?<![A-Z]){nm}(?![A-Z])", upper))
            positions.append(hits[-1].start() if hits else -1)
        found = all(p >= 0 for p in positions)
        ordered = found and positions == sorted(positions) and len(set(positions)) == len(positions)
        return {"correct": ordered, "method": "sequence", "positions": positions}
    return {"correct": False, "method": "unknown"}


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[int(k)]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def pct_line(xs: list[float]) -> dict[str, float | None]:
    return {
        "n": len(xs),
        "min": round(min(xs), 1) if xs else None,
        "p50": round(percentile(xs, 50), 1) if xs else None,
        "p90": round(percentile(xs, 90), 1) if xs else None,
        "p99": round(percentile(xs, 99), 1) if xs else None,
        "max": round(max(xs), 1) if xs else None,
        "mean": round(sum(xs) / len(xs), 1) if xs else None,
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def resolve_manifest(path: str) -> Path:
    p = Path(path)
    if p.exists():
        return p
    if path == DEFAULT_MANIFEST and Path(CONTAINER_MANIFEST).exists():
        return Path(CONTAINER_MANIFEST)
    raise FileNotFoundError(f"manifest not found: {path}")


def run_real_case(ws_args: dict[str, Any], case: dict[str, Any],
                   manifest_dir: Path, args: argparse.Namespace,
                   rows: list[dict[str, Any]]) -> dict[str, Any]:
    video_path = Path(case["video"])
    if not video_path.is_absolute():
        video_path = manifest_dir / video_path
    if not video_path.exists():
        raise FileNotFoundError(str(video_path))
    w, h = (int(x) for x in args.frame_size.lower().split("x"))
    t_start = time.perf_counter()
    sampled = sample_video(str(video_path), args.max_frames, w, h,
                           sampling=args.sampling)
    timestamps = [ts for _, ts in sampled]
    ws = open_session(ws_args["host"], ws_args["port"], args.model,
                      args.budget, w, h, effort=args.effort)
    vision_ms: list[float] = []
    compact_ms: list[float] = []
    max_cur = 0
    max_compactions = 0
    try:
        for i, (img, ts) in enumerate(sampled, 1):
            if args.stamp_time:
                img = draw_time_pill(img, ts)
            ack = ingest_frame(ws, img, i, w, h, title=case["id"],
                               timestamp_sec=ts)
            vision_ms.append(float(ack.get("last_vision_ms", 0.0)))
            compact_ms.append(float(ack.get("last_compact_ms", 0.0)))
            max_cur = max(max_cur, int(ack.get("cur_tokens", 0)))
            max_compactions = max(max_compactions,
                                  int(ack.get("compactions", 0)))
        ingest_s = time.perf_counter() - t_start

        qrows = []
        for q in case["questions"]:
            prompt = build_mcq_prompt(q, args.effort)
            r = ask_with_retry(ws, prompt)
            wall = r["wall_ms"]
            letter, method = parse_letter(r["text"])
            correct = letter == q["answer"]
            ntok, est = count_tokens(r["text"])
            qrows.append({
                "qid": q["qid"], "suite": case["suite"],
                "category": q.get("category", case["category"]),
                "expected": q["answer"], "parsed": letter,
                "parse_method": method,
                "correct": correct,
                "ttft_ms": round(r["ttft_ms"] or -1, 1),
                "wall_ms": round(wall, 1),
                "decode_ms": round(r["decode_ms"], 1),
                "tokens": ntok, "tokens_estimated": est,
                "tok_s": round(ntok / max(1e-3, r["decode_ms"] / 1000.0), 1)
                         if r["decode_ms"] > 5 else None,
                "completed": r["completed"], "raw": r["text"][:400],
                "errors": r["errors"][:1], "attempts": r.get("attempts", 1),
            })
            rows.append(qrows[-1])
    finally:
        ws.close()
    return {
        "case_id": case["id"], "suite": case["suite"],
        "category": case["category"], "video": str(video_path),
        "sampling": args.sampling, "stamp_time": bool(args.stamp_time),
        "frames_sampled": len(sampled),
        "frame_timestamps_sec": [round(t, 2) for t in timestamps],
        "ingest_wall_s": round(ingest_s, 2),
        "vision_ms_per_frame": round(sum(vision_ms) / len(vision_ms), 2)
            if vision_ms else None,
        "vision_ms_total": round(sum(vision_ms), 1),
        "compact_ms_total": round(sum(compact_ms), 2),
        "max_cur_tokens": max_cur, "max_compactions": max_compactions,
        "questions": qrows,
    }


def run_synth_case(ws_args: dict[str, Any], spec: dict[str, Any],
                   args: argparse.Namespace,
                   rows: list[dict[str, Any]]) -> dict[str, Any]:
    w, h = (int(x) for x in args.frame_size.lower().split("x"))
    n = spec["frames"]
    ws = open_session(ws_args["host"], ws_args["port"], args.model,
                      args.budget, w, h, effort=args.effort)
    vision_ms: list[float] = []
    max_cur = 0
    max_compactions = 0
    t0 = time.perf_counter()
    try:
        for i in range(1, n + 1):
            img = synth_frame(spec["id"], i, n, w, h)
            ack = ingest_frame(ws, img, i, w, h, title=spec["id"],
                               timestamp_sec=float(i))
            vision_ms.append(float(ack.get("last_vision_ms", 0.0)))
            max_cur = max(max_cur, int(ack.get("cur_tokens", 0)))
            max_compactions = max(max_compactions,
                                  int(ack.get("compactions", 0)))
        r = ask_with_retry(ws, spec["question"])
        grade = grade_synth(spec, r["text"])
        ntok, est = count_tokens(r["text"])
        qrow = {
            "qid": spec["id"], "suite": "hard_synth",
            "category": spec["category"],
            "expected": spec["grade"].get("value", spec["grade"].get("pattern")),
            "parsed": None, "grade_method": grade["method"],
            "correct": grade["correct"],
            "ttft_ms": round(r["ttft_ms"] or -1, 1),
            "wall_ms": round(r["wall_ms"], 1),
            "decode_ms": round(r["decode_ms"], 1),
            "tokens": ntok, "tokens_estimated": est,
            "tok_s": round(ntok / max(1e-3, r["decode_ms"] / 1000.0), 1)
                     if r["decode_ms"] > 5 else None,
            "completed": r["completed"], "raw": r["text"][:400],
            "grade_detail": grade, "errors": r["errors"][:1],
            "attempts": r.get("attempts", 1),
        }
        rows.append(qrow)
    finally:
        ws.close()
    return {
        "case_id": spec["id"], "suite": "hard_synth",
        "category": spec["category"], "frames_sent": n,
        "ingest_wall_s": round(time.perf_counter() - t0, 2),
        "vision_ms_per_frame": round(sum(vision_ms) / len(vision_ms), 2),
        "max_cur_tokens": max_cur, "max_compactions": max_compactions,
        "questions": [qrow],
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def block(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        correct = sum(1 for r in sub if r["correct"])
        parse_rows = [r for r in sub if "parse_method" in r]
        parsed = sum(1 for r in parse_rows
                     if r.get("parsed") not in (None, "unparsed", "empty"))
        ttft = [r["ttft_ms"] for r in sub if r.get("ttft_ms", -1) >= 0]
        return {
            "n": n, "correct": correct,
            "accuracy": round(correct / n, 4) if n else None,
            "parsed": parsed, "parse_n": len(parse_rows),
            "parse_rate": round(parsed / len(parse_rows), 4) if parse_rows else None,
            "ttft": pct_line(ttft),
        }
    by_suite: dict[str, list[dict]] = {}
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_suite.setdefault(r.get("suite", "?"), []).append(r)
        by_cat.setdefault(f"{r.get('suite','?')}/{r['category']}", []).append(r)
    return {
        "overall": block(rows),
        "by_suite": {k: block(v) for k, v in sorted(by_suite.items())},
        "by_category": {k: block(v) for k, v in sorted(by_cat.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Sky hard long-video suite")
    ap.add_argument("--ws-host", default="127.0.0.1")
    ap.add_argument("--ws-port", type=int, default=43501)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--budget", type=int, default=BUDGET_TOKENS)
    ap.add_argument("--max-frames", type=int, default=48)
    ap.add_argument("--frame-size", default="640x360")
    ap.add_argument("--suite", choices=["all", "lvbench", "mlvu",
                                       "streaming", "hard_synth"], default="all")
    ap.add_argument("--limit", type=int, default=0,
                    help="max real-video cases to process (0 = all); "
                         "hard_synth honors it as the synth-case count")
    ap.add_argument("--effort", choices=["none", "minimal", "low"],
                    default="minimal")
    ap.add_argument("--sampling", choices=["hybrid", "uniform"],
                    default="hybrid",
                    help="hybrid=65%% uniform + 35%% luma-diff peak frames; "
                         "uniform=evenly spaced only")
    ap.add_argument("--stamp-time", dest="stamp_time", action="store_true",
                    default=True, help="draw t=MM:SS pill on real-video frames")
    ap.add_argument("--no-stamp-time", dest="stamp_time", action="store_false",
                    help="disable the t=MM:SS pill")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--report", default="benchmarks/sky_lvbench_hard_report.json")
    args = ap.parse_args()

    w, h = (int(x) for x in args.frame_size.lower().split("x"))
    print(f"=== Sky LVBench hard suite ws={args.ws_host}:{args.ws_port} "
          f"model={args.model} budget={args.budget} frames={args.max_frames} "
          f"size={w}x{h} suite={args.suite} effort={args.effort} "
          f"sampling={args.sampling} stamp={args.stamp_time} ===",
          flush=True)

    # hard_synth needs no dataset/manifest and runs anywhere.
    manifest_path: Path | None = None
    manifest_dir: Path | None = None
    cases: list[dict[str, Any]] = []
    if args.suite != "hard_synth":
        try:
            manifest_path = resolve_manifest(args.manifest)
            manifest = json.loads(manifest_path.read_text())
        except Exception as exc:
            print(f"FATAL: cannot load manifest {args.manifest}: {exc!r}",
                  file=sys.stderr)
            return 2
        manifest_dir = manifest_path.parent
        cases = manifest["cases"]
        if args.suite != "all":
            cases = [c for c in cases if c["suite"] == args.suite]
        if args.limit:
            cases = cases[: args.limit]
    synth_specs = SYNTH_CASES
    if args.suite == "lvbench":
        synth_specs = []
    elif args.suite in ("mlvu", "streaming"):
        synth_specs = []
    elif args.suite == "hard_synth":
        cases = []
        if args.limit:
            synth_specs = synth_specs[: args.limit]

    ws_args = {"host": args.ws_host, "port": args.ws_port}
    rows: list[dict[str, Any]] = []
    case_reports: list[dict[str, Any]] = []
    wall0 = time.perf_counter()
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    def build_report() -> dict[str, Any]:
        agg = aggregate(rows)
        vision_all = [c.get("vision_ms_per_frame") for c in case_reports
                      if c.get("vision_ms_per_frame")]
        return {
            "target": f"ws://{args.ws_host}:{args.ws_port}/v1/realtime",
            "model": args.model, "budget": args.budget,
            "max_frames": args.max_frames, "frame_size": args.frame_size,
            "effort": args.effort, "suite": args.suite, "limit": args.limit,
            "sampling": args.sampling, "stamp_time": bool(args.stamp_time),
            "manifest": str(manifest_path) if manifest_path else None,
            "wall_s": round(time.perf_counter() - wall0, 2),
            "vision_ms_per_frame_mean": round(sum(vision_all) / len(vision_all), 2)
                if vision_all else None,
            "aggregate": agg,
            "cases": case_reports,
        }

    def save_report() -> None:
        try:
            report_path.write_text(
                json.dumps(build_report(), ensure_ascii=False, indent=1))
        except OSError as exc:
            print(f"WARN: report write failed: {exc}", file=sys.stderr)

    for ci, case in enumerate(cases, 1):
        print(f"[{ci}/{len(cases)}] {case['suite']}/{case['id']} "
              f"({len(case['questions'])} Q)", flush=True)
        try:
            rep = run_real_case(ws_args, case, manifest_dir, args, rows)
        except Exception as exc:
            print(f"  CASE ERROR {case['id']}: {exc!r}", file=sys.stderr,
                  flush=True)
            case_reports.append({"case_id": case["id"],
                                 "suite": case["suite"], "error": repr(exc)})
            save_report()
            continue
        case_reports.append(rep)
        for q in rep["questions"]:
            print(f"    {'OK ' if q['correct'] else 'MISS'} "
                  f"{q['category']:12s} exp={q['expected']} "
                  f"got={q['parsed']} ttft={q['ttft_ms']}ms "
                  f"raw={q['raw'][:60]!r}", flush=True)
        print(f"    ingest {rep['frames_sampled']}f "
              f"vision={rep['vision_ms_per_frame']}ms/f "
              f"cur={rep['max_cur_tokens']} cmp={rep['max_compactions']} "
              f"wall={rep['ingest_wall_s']}s", flush=True)
        save_report()
    for si, spec in enumerate(synth_specs, 1):
        print(f"[synth {si}/{len(synth_specs)}] {spec['id']} "
              f"({spec['frames']}f)", flush=True)
        try:
            rep = run_synth_case(ws_args, spec, args, rows)
        except Exception as exc:
            print(f"  CASE ERROR {spec['id']}: {exc!r}", file=sys.stderr,
                  flush=True)
            case_reports.append({"case_id": spec["id"],
                                 "suite": "hard_synth", "error": repr(exc)})
            save_report()
            continue
        case_reports.append(rep)
        q = rep["questions"][0]
        print(f"    {'OK ' if q['correct'] else 'MISS'} "
              f"{q['category']:12s} ttft={q['ttft_ms']}ms "
              f"cmp={rep['max_compactions']} raw={q['raw'][:80]!r}",
              flush=True)
        save_report()

    report = build_report()
    save_report()
    wall_s = report["wall_s"]
    agg = report["aggregate"]

    print("\n=== ACCURACY ===")
    for name, blk in agg["by_suite"].items():
        print(f"  {name:10s} {blk['correct']}/{blk['n']} "
              f"acc={blk['accuracy']} parse={blk['parse_rate']} "
              f"ttft_p50={blk['ttft']['p50']}ms p90={blk['ttft']['p90']}ms")
    print("  by category:")
    for name, blk in agg["by_category"].items():
        print(f"    {name:28s} {blk['correct']}/{blk['n']} "
              f"acc={blk['accuracy']}")
    o = agg["overall"]
    print(f"  OVERALL {o['correct']}/{o['n']} acc={o['accuracy']} "
          f"ttft={o['ttft']}")
    print(f"  vision mean {report['vision_ms_per_frame_mean']} ms/frame | "
          f"wall {wall_s}s | report {report_path}")
    case_errors = [c for c in case_reports if c.get("error")]
    if case_errors:
        print(f"  case errors: {len(case_errors)} "
              f"({', '.join(c['case_id'] for c in case_errors)})")
    # No measured questions means a dead server / bad invocation: non-zero so
    # orchestration does not read a false green. Low accuracy is not a failure.
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
