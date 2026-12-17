#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sub-100 ms full-duplex TTFT bench for the deepseek-v41-native realtime stack.

Thirty consecutive turns on ONE ws:// session (realistic shared KV path):

  * 10 pure-text reactive turns
  * 10 live screen-watch visual QA turns (one fresh frame into visual_shared
    16K KV per turn, then the QA)
  * 10 mid-decode barge-in / visual-update re-query turns (long generation is
    cancelled by an interrupt=true frame carrying a new key, then re-queried)

Client-observed metrics: exact TTFT (send -> first response.text.delta), total
turn wall latency, barge cancel latency, server vision_ms / compact_ms from
screen.memory.updated acks, and decode tok/s (exact DeepSeek tokenizer when
present, estimated otherwise). Reports min/p50/p90/p99/max TTFT and an explicit
<100 ms verdict on the median.

Stdlib WebSocket client; Pillow only for the synthetic screen frames.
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

DEFAULT_MODEL = "deepseek-v41-native"
BUDGET_TOKENS = 16384
TEXT_TURNS = 10
VISUAL_TURNS = 10
BARGE_TURNS = 10
QUERY_TIMEOUT_S = 120.0

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/PingFang.ttc",
]
_font_cache: dict[int, Any] = {}


def font(size: int) -> Any:
    if size not in _font_cache:
        for p in _FONT_CANDIDATES:
            if os.path.exists(p):
                try:
                    f = ImageFont.truetype(p, size)
                    _font_cache[size] = f
                    return f
                except Exception:
                    pass
        _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


# --------------------------------------------------------------------------- WS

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
                raise EOFError("handshake closed")
            buf += chunk
        if b" 101 " not in buf.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"handshake failed: {buf[:200]!r}")
        self.buf = buf.split(b"\r\n\r\n", 1)[1]
        self._lock = threading.Lock()

    def send_json(self, obj: dict[str, Any]) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        mask = os.urandom(4)
        h = bytearray([0x81])
        n = len(data)
        if n < 126:
            h.append(0x80 | n)
        elif n < 65536:
            h.extend([0x80 | 126, n >> 8 & 0xFF, n & 0xFF])
        else:
            h.append(0x80 | 127)
            h.extend(struct.pack("!Q", n))
        h.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        with self._lock:
            self.s.sendall(bytes(h) + masked)

    def _exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            c = self.s.recv(65536)
            if not c:
                raise EOFError("closed")
            self.buf += c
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
            pl = self._exact(ln)
            if mask:
                pl = bytes(b ^ mask[i & 3] for i, b in enumerate(pl))
            if op == 8:
                raise EOFError("close")
            if op == 9:  # ping -> pong
                self._send_control(0xA, payload)
                continue
            if op == 1:
                return json.loads(pl.decode())

    def _send_control(self, op: int, payload: bytes) -> None:
        mask = os.urandom(4)
        hdr = bytearray([0x80 | op, 0x80 | len(payload)])
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        with self._lock:
            self.s.sendall(bytes(hdr) + masked)

    def close(self) -> None:
        try:
            self.s.close()
        except Exception:
            pass


def open_session(host: str, port: int, model: str, budget: int,
                 w: int, h: int, max_new_tokens: int,
                 effort: str = "none") -> MiniWS:
    q = urllib.parse.urlencode({
        "intent": "transcription", "model": model,
        "visual_budget_tokens": str(budget)})
    ws = MiniWS(host, port, f"/v1/realtime?{q}")
    ws.send_json({
        "type": "session.update",
        "session": {
            "input_audio_format": "pcm16", "turn_detection": None,
            "audio_output": None, "max_new_tokens": max_new_tokens,
            "reasoning_effort": effort,
            "computer_use": {"enabled": True, "visual_budget_tokens": budget,
                             "max_steps": 4, "screen_width": w,
                             "screen_height": h},
        },
    })
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        if ev.get("type") == "transcription_session.updated":
            return ws
    raise RuntimeError("session handshake timeout")


# --------------------------------------------------------------------------- frames

def key_frame(key: str, w: int, h: int, bg=(16, 28, 48),
              accent=(37, 99, 235)) -> Image.Image:
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 50], fill=(8, 12, 22))
    d.text((18, 12), "LIVE SCREEN / VISUAL SHARED", fill=(148, 163, 184),
           font=font(22))
    d.rounded_rectangle([60, 110, w - 60, 250], radius=22,
                        fill=(255, 255, 255), outline=accent, width=6)
    d.text((95, 140), "CURRENT KEY", fill=(30, 41, 59), font=font(30))
    d.text((95, 180), key, fill=(180, 24, 24), font=font(58))
    return im


def data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def send_frame(ws: MiniWS, im: Image.Image, seq: int, w: int, h: int,
                interrupt: bool = False) -> dict[str, Any]:
    payload = {
        "type": "input_screen_frame", "image": data_url(im),
        "width": w, "height": h, "cursor_x": w // 2, "cursor_y": h // 2,
        "front_app": "DuplexBench", "window_title": "live",
        "focused_role": "", "secure_input": False, "frame_seq": seq,
    }
    if interrupt:
        payload["interrupt"] = True
    ws.send_json(payload)


def wait_memory(ws: MiniWS, seq: int, timeout: float = 20.0,
                carry: dict[str, Any] | None = None) -> tuple[dict[str, Any], bool]:
    """Return (stats ack, confirmed). A timeout yields ({}, False) so callers
    never record a fabricated 0 ms vision sample."""
    if carry and "cur_tokens" in carry and carry.get("frame_seq", seq) >= seq:
        return carry, True
    deadline = time.time() + timeout
    latest = carry or {}
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        if ev.get("type") == "computer.status" and ev.get("phase") == "visual_error":
            return {"visual_error": ev.get("detail")}, False
        if ev.get("type") == "screen.memory.updated" and "cur_tokens" in ev:
            latest = ev
            if ev.get("frame_seq", seq) >= seq:
                return ev, True
    return latest, False


# --------------------------------------------------------------------------- tokens

_TOK = None
_TRIED = False
TOK_PATHS = [
    "/data01/models/DeepSeek-V4.1-Flash-1214/tokenizer.json",
    "/data01/models/dsv41-test/tokenizer.json",
]


def count_tokens(text: str) -> tuple[int, bool]:
    global _TOK, _TRIED
    if not _TRIED:
        _TRIED = True
        try:
            from tokenizers import Tokenizer
            for p in TOK_PATHS:
                if os.path.exists(p):
                    _TOK = Tokenizer.from_file(p)
                    break
        except Exception:
            _TOK = None
    if _TOK is not None:
        return len(_TOK.encode(text).ids), False
    cjk = len(re.findall(r"[一-鿿]", text))
    return cjk + len(re.findall(r"[A-Za-z0-9]+", text)), True


# --------------------------------------------------------------------------- turns

def collect_turn(ws: MiniWS, timeout: float = QUERY_TIMEOUT_S,
                 stop_on_cancel: bool = False,
                 t0: float | None = None) -> dict[str, Any]:
    """Collect one response after an input_text/long prompt was sent."""
    if t0 is None:
        t0 = time.perf_counter()
    parts: list[str] = []
    ttft = None
    last_delta = t0
    completed = cancelled = False
    errors: list[dict] = []
    stats: dict[str, Any] = {}
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
        except socket.timeout:
            break
        tp = ev.get("type", "")
        now = time.perf_counter()
        if tp == "response.text.delta":
            if ttft is None:
                ttft = (now - t0) * 1000.0
            parts.append(ev.get("text", ""))
            last_delta = now
        elif tp == "screen.memory.updated":
            stats = ev
        elif tp == "response.cancelled":
            cancelled = True
            if stop_on_cancel:
                break
        elif tp in ("error", "response.failed"):
            errors.append(ev)
            break
        elif tp == "response.completed":
            completed = True
            break
    text = "".join(parts)
    return {
        "text": text, "ttft_ms": ttft,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
        "decode_ms": max(0.0, (last_delta - t0) * 1000.0 - (ttft or 0.0)),
        "completed": completed, "cancelled": cancelled,
        "errors": errors, "stats": stats,
    }


def ask(ws: MiniWS, prompt: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    ws.send_json({"type": "input_text", "text": prompt})
    return collect_turn(ws, t0=t0)


def drain(ws: MiniWS, seconds: float = 0.4) -> None:
    end = time.time() + seconds
    while time.time() < end:
        try:
            ws.recv_json(timeout=max(0.05, end - time.time()))
        except Exception:
            break


def tok_rate(r: dict[str, Any]) -> tuple[float | None, int, bool]:
    n, est = count_tokens(r["text"])
    if r["decode_ms"] > 5 and n > 0:
        return round(n / (r["decode_ms"] / 1000.0), 1), n, est
    return None, n, est


# --------------------------------------------------------------------------- phases

TEXT_PROMPTS = [
    "用一句话说明水在标准大气压下的沸点。",
    "只输出数字：17 乘以 23 等于多少？",
    "用一句话介绍杭州。",
    "地球绕太阳一周大约需要多少天？只回答数字。",
    "用一句话解释什么是光合作用。",
    "只输出英文单词：苹果的英文是什么？",
    "中国最长的河流是哪条？只回答河名。",
    "用一句话说明闪电和雷声的关系。",
    "计算 128 加 256，只输出结果数字。",
    "用一句话描述春天的一个典型景象。",
]

LONG_TOPICS = [
    "深海生态系统", "城市公共交通", "可再生能源", "人工智能推理",
    "热带雨林保护", "量子计算", "精准农业", "现代物流",
    "太空探索", "微生物与健康",
]


def run_text_phase(ws, w, h, records):
    for i, prompt in enumerate(TEXT_PROMPTS, 1):
        r = ask(ws, prompt)
        tps, ntok, est = tok_rate(r)
        rec = {
            "turn": len(records) + 1, "phase": "text", "index": i,
            "prompt": prompt, "ttft_ms": round(r["ttft_ms"] or -1, 1),
            "latency_ms": round(r["wall_ms"], 1),
            "decode_tok_s": tps, "tokens": ntok, "tokens_estimated": est,
            "completed": r["completed"], "cancelled": r["cancelled"],
            "reply": r["text"][:200], "errors": r["errors"][:1],
        }
        records.append(rec)
        print(f"  text {i:2d}/10 ttft={rec['ttft_ms']:8.1f}ms "
              f"wall={rec['latency_ms']:8.1f}ms tok/s={tps}", flush=True)


def run_visual_phase(ws, w, h, records):
    for i in range(1, VISUAL_TURNS + 1):
        key = f"VIS-{i:02d}-{7000 + i * 13}"
        send_frame(ws, key_frame(key, w, h), 100 + i, w, h)
        ack, ack_ok = wait_memory(ws, 100 + i)
        vision_ms = float(ack.get("last_vision_ms", 0.0)) if ack_ok else None
        compact_ms = float(ack.get("last_compact_ms", 0.0)) if ack_ok else None
        cur = int(ack.get("cur_tokens", 0)) if ack_ok else None
        r = ask(ws, "不要调用工具。只读出画面里 CURRENT KEY 后面的字符串，"
                    "只输出该字符串。")
        tps, ntok, est = tok_rate(r)
        ok = key.replace("-", "").upper() in re.sub(r"[^A-Z0-9]", "", r["text"].upper())
        rec = {
            "turn": len(records) + 1, "phase": "visual", "index": i,
            "expected_key": key, "recall_ok": ok,
            "ttft_ms": round(r["ttft_ms"] or -1, 1),
            "latency_ms": round(r["wall_ms"], 1),
            "decode_tok_s": tps, "tokens": ntok, "tokens_estimated": est,
            "vision_ms": round(vision_ms, 2) if vision_ms is not None else None,
            "compact_ms": round(compact_ms, 3) if compact_ms is not None else None,
            "cur_tokens": cur, "frame_ack_ok": ack_ok,
            "completed": r["completed"],
            "reply": r["text"][:200], "errors": r["errors"][:1],
        }
        records.append(rec)
        print(f"  vis  {i:2d}/10 ttft={rec['ttft_ms']:8.1f}ms "
              f"vision={fmt_ms(vision_ms)}ms recall={'OK' if ok else 'MISS'} "
              f"{key}", flush=True)


def run_barge_phase(ws, w, h, records):
    for i in range(1, BARGE_TURNS + 1):
        new_key = f"BARGE-{i:02d}-{3100 + i * 29}"
        prompt = (f"请围绕“{LONG_TOPICS[i - 1]}”写一篇至少 250 字的详细说明，"
                  "分成四个小节，每节都要展开论述，尽量写长一些。")
        t0 = time.perf_counter()
        ws.send_json({"type": "input_text", "text": prompt})
        # wait for first delta of the long generation
        pre_ttft = None
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                ev = ws.recv_json(timeout=5)
            except socket.timeout:
                continue
            if ev.get("type") == "response.text.delta":
                pre_ttft = (time.perf_counter() - t0) * 1000
                break
            if ev.get("type") in ("response.completed", "error"):
                break
        # barge with a fresh visual update
        seq = 200 + i
        tb = time.perf_counter()
        send_frame(ws, key_frame(new_key, w, h, bg=(12, 40, 30),
                                 accent=(22, 163, 74)),
                   seq, w, h, interrupt=True)
        cancel_ms = None
        stats: dict[str, Any] = {}
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                ev = ws.recv_json(timeout=max(0.5, deadline - time.time()))
            except socket.timeout:
                break
            if ev.get("type") == "response.cancelled":
                cancel_ms = (time.perf_counter() - tb) * 1000
                break
            if ev.get("type") == "screen.memory.updated":
                stats = ev
            if ev.get("type") == "response.completed":
                break
        ack, ack_ok = wait_memory(ws, seq, carry=stats)
        vision_ms = float(ack.get("last_vision_ms", 0.0)) if ack_ok else None
        compact_ms = float(ack.get("last_compact_ms", 0.0)) if ack_ok else None
        drain(ws, 0.25)
        # re-query the new key; this is the measured post-barge TTFT
        r = ask(ws, "不要调用工具。最新画面 CURRENT KEY 后面的字符串是什么？"
                    "只输出该字符串。")
        tps, ntok, est = tok_rate(r)
        ok = new_key.replace("-", "").upper() in re.sub(
            r"[^A-Z0-9]", "", r["text"].upper())
        cycle_ms = (time.perf_counter() - t0) * 1000
        rec = {
            "turn": len(records) + 1, "phase": "barge", "index": i,
            "expected_key": new_key, "recall_ok": ok,
            "pre_barge_ttft_ms": round(pre_ttft or -1, 1),
            "cancel_ms": round(cancel_ms or -1, 1),
            "ttft_ms": round(r["ttft_ms"] or -1, 1),
            "latency_ms": round(r["wall_ms"], 1),
            "barge_cycle_ms": round(cycle_ms, 1),
            "decode_tok_s": tps, "tokens": ntok, "tokens_estimated": est,
            "vision_ms": round(vision_ms, 2) if vision_ms is not None else None,
            "compact_ms": round(compact_ms, 3) if compact_ms is not None else None,
            "frame_ack_ok": ack_ok,
            "cancelled": cancel_ms is not None,
            "completed": r["completed"], "reply": r["text"][:200],
            "errors": r["errors"][:1],
        }
        records.append(rec)
        print(f"  barge {i:2d}/10 preTTFT={rec['pre_barge_ttft_ms']:8.1f} "
              f"cancel={rec['cancel_ms']:7.1f} reTTFT={rec['ttft_ms']:8.1f} "
              f"recall={'OK' if ok else 'MISS'}", flush=True)


# --------------------------------------------------------------------------- stats

def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return xs[int(k)]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def dist(xs):
    xs = [x for x in xs if x is not None and x >= 0]
    if not xs:
        return None
    return {"n": len(xs), "min": round(min(xs), 1),
            "p50": round(pct(xs, 50), 1), "p90": round(pct(xs, 90), 1),
            "p99": round(pct(xs, 99), 1), "max": round(max(xs), 1),
            "mean": round(sum(xs) / len(xs), 1)}


def fmt_ms(x) -> str:
    return f"{x:.0f}" if isinstance(x, (int, float)) and x >= 0 else "NA"


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-duplex sub-100ms TTFT bench")
    ap.add_argument("--ws-host", default="127.0.0.1")
    ap.add_argument("--ws-port", type=int, default=43501)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--budget", type=int, default=BUDGET_TOKENS)
    ap.add_argument("--frame-size", default="640x360")
    ap.add_argument("--effort", choices=["none", "minimal", "low"], default="none")
    ap.add_argument("--report", default="benchmarks/sky_ttft_duplex_report.json")
    args = ap.parse_args()
    w, h = (int(x) for x in args.frame_size.lower().split("x"))

    print(f"=== Full-duplex TTFT bench ws={args.ws_host}:{args.ws_port} "
          f"model={args.model} budget={args.budget} ===", flush=True)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    warmup: dict[str, Any] = {}
    wall0 = time.perf_counter()
    fatal = None
    ws = None
    try:
        ws = open_session(args.ws_host, args.ws_port, args.model, args.budget,
                          w, h, max_new_tokens=512, effort=args.effort)
        # warmup (not measured): text + one visual frame
        wr = ask(ws, "你好，用一句话回应。")
        warmup["text_ttft_ms"] = round(wr["ttft_ms"] or -1, 1)
        print(f"warmup text ttft={fmt_ms(wr['ttft_ms'])}ms", flush=True)
        send_frame(ws, key_frame("WARMUP-0", w, h), 99, w, h)
        wack, wok = wait_memory(ws, 99)
        wr2 = ask(ws, "只输出 OK。")
        warmup["visual_ttft_ms"] = round(wr2["ttft_ms"] or -1, 1)
        warmup["vision_ms"] = round(float(wack.get("last_vision_ms", 0.0)), 2) if wok else None
        print(f"warmup visual ttft={fmt_ms(wr2['ttft_ms'])}ms", flush=True)

        print("-- phase 1/3: 10 reactive text turns --", flush=True)
        run_text_phase(ws, w, h, records)
        print("-- phase 2/3: 10 live screen-watch visual turns --", flush=True)
        run_visual_phase(ws, w, h, records)
        print("-- phase 3/3: 10 mid-decode barge / re-query turns --",
              flush=True)
        run_barge_phase(ws, w, h, records)
    except Exception as exc:
        fatal = repr(exc)
        print(f"FATAL: {fatal}", file=sys.stderr, flush=True)
    finally:
        if ws is not None:
            ws.close()

    wall_s = round(time.perf_counter() - wall0, 2)
    ttfts = [r["ttft_ms"] for r in records]
    overall = dist(ttfts)
    phases = {}
    for ph in ("text", "visual", "barge"):
        phases[ph] = dist([r["ttft_ms"] for r in records if r["phase"] == ph])
    lat = dist([r["latency_ms"] for r in records])
    vision = [r["vision_ms"] for r in records if "vision_ms" in r]
    compact = [r["compact_ms"] for r in records if "compact_ms" in r]
    tps = [r["decode_tok_s"] for r in records if r.get("decode_tok_s")]
    recalls = [r.get("recall_ok") for r in records if "recall_ok" in r]
    cancels = [r["cancel_ms"] for r in records if r.get("cancel_ms") is not None and r["cancel_ms"] >= 0]
    p50 = overall["p50"] if overall else None
    failed_turns = sum(1 for r in records if r["ttft_ms"] < 0)
    # A latency gate must not pass when turns failed or coverage is short:
    # failed turns are unmeasured, not fast.
    coverage_ok = len(records) == TEXT_TURNS + VISUAL_TURNS + BARGE_TURNS
    verdict_pass = (coverage_ok and failed_turns == 0 and p50 is not None
                    and p50 < 100.0)

    report = {
        "target": f"ws://{args.ws_host}:{args.ws_port}/v1/realtime",
        "model": args.model, "budget": args.budget,
        "frame_size": args.frame_size, "turns": len(records),
        "expected_turns": TEXT_TURNS + VISUAL_TURNS + BARGE_TURNS,
        "failed_turns": failed_turns, "coverage_ok": coverage_ok,
        "warmup": warmup,
        "wall_s": wall_s, "fatal_error": fatal,
        "ttft_ms_overall": overall, "ttft_ms_by_phase": phases,
        "turn_latency_ms": lat,
        "barge_cancel_ms": dist(cancels),
        "vision_ms": dist(vision) if vision else None,
        "compact_ms": dist(compact) if compact else None,
        "decode_tok_s": dist(tps) if tps else None,
        "recall": {"ok": sum(1 for x in recalls if x),
                   "n": len(recalls)},
        "gate_ms": 100, "verdict": "PASS" if verdict_pass else "FAIL",
        "verdict_basis": "all 30 turns measured; median client TTFT < 100 ms",
        "records": records,
    }
    rp = report_path
    try:
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    except OSError as exc:
        print(f"WARN report write: {exc}", file=sys.stderr)

    print("\n=== DUPLEX TTFT VERDICT ===")
    print(f"  overall TTFT {overall}")
    for ph, d in phases.items():
        print(f"  {ph:8s} TTFT {d}")
    print(f"  turn latency {lat}")
    print(f"  barge cancel {dist(cancels)}")
    print(f"  vision_ms {dist(vision) if vision else None}")
    print(f"  compact_ms {dist(compact) if compact else None}")
    print(f"  decode tok/s {dist(tps) if tps else None}")
    print(f"  visual recall {report['recall']}")
    print(f"  failed TTFT turns: {failed_turns}; coverage ok: {coverage_ok}")
    print(f"  wall {wall_s}s | report {rp}")
    print(f"  GATE <100ms median: {'PASS' if verdict_pass else 'FAIL'} "
          f"(p50={p50}ms)")
    if fatal:
        print(f"  FATAL: {fatal}")
        return 2
    return 0 if verdict_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
