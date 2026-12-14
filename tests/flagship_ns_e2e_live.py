#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""W123-2 flagship NS-01..NS-08 live end-to-end suite.

Drives the REAL 100% pure C++/CUDA stack: ``umm-infer serve`` plus the native
asr / tts / inkling2 / h3-unified stages over HTTP/SSE, a raw RFC6455 WebSocket
for /v1/realtime, and a minimal stdlib ZMTP/3.1 NULL REQ client for the P3b
cubin / P3c .so control planes. No mocks, no Python inference.

Stdlib only. ffmpeg/ffprobe are used for real media verification. The module is
importable under ``python3 -I`` by ``flagship_ns_e2e_test.py``; network and
subprocess work happens only in :class:`FlagshipSuite`.

Run inside the container (or any host that can reach the stack):

    python3 -I tests/flagship_ns_e2e_live.py \
        --base-url http://127.0.0.1:43401 \
        --realtime-url ws://127.0.0.1:43402/v1/realtime \
        --out-dir /tmp/w123-2/e2e --report /tmp/w123-2/e2e-report.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import wave
from array import array
from pathlib import Path
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Frozen prompts / thresholds (see docs/north-star-cases.md and W123 gates)
# ---------------------------------------------------------------------------

NS01_PROMPT = "用通俗方式讲清黑洞吸积盘和引力透镜，配示意图和动态演示"
NS03_TEXT_PROMPT = "Prove that there are infinitely many prime numbers in exactly three short steps."
NS03_STATIC_PROMPT = "画一张清晰的双层住宅剖面示意图，只要一张静图，不要视频。"
NS03_DYNAMIC_PROMPT = (
    "先画一张双摆初始状态的示意图，再用一段动态视频演示双摆的混沌运动。"
)
NS03_FOLLOWUP_SETUP = (
    "请记住代号「蓝鹦鹉-427」。然后用三句话解释什么是递归。"
)
NS03_FOLLOWUP_ASK = "我刚才让你记住的代号是什么？只回答代号本身。"

NS05_QUESTION = "Describe this video scene in three short sentences."
NS05_FOLLOWUP = ("把这个场景改成赛博朋克夜景并动起来：先生成一张赛博朋克夜景"
                 "关键帧静图，再基于这张图生成动态视频。")

NS06_KEYFRAME_PROMPT = (
    "A cozy wooden lighthouse on a rocky cliff at golden sunset, warm light "
    "from the lantern room, calm sea, highly detailed cinematic illustration"
)
NS06_EDIT_PROMPT = (
    "Transform the same lighthouse into a cyberpunk neon tower at night, "
    "purple and cyan neon signs, rain, wet reflective rocks, futuristic city"
)
NS06_MOTION_PROMPT = (
    "Neon signs flicker, rain falls, clouds drift, camera slowly pushes in"
)
NS02_MOTION_PROMPT = "Gentle camera push-in, soft waves moving, light shimmering"

# Hard quality gates from the H3 native SM90 contracts / this task.
GATE_FIRST_FRAME_PSNR_DB = 24.0
GATE_MOTION_L1 = 12.0
GATE_EDIT_L1_VS_SOURCE = 15.0
GATE_EDIT_L1_VS_T2I = 10.0
GATE_ABORT_CANCEL_MS = 1000.0
GATE_FFMPEG = "ffmpeg"
GATE_FFPROBE = "ffprobe"

LEAK_RE = re.compile(r"\[\[[^\[\]]*\]\]")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested offline)
# ---------------------------------------------------------------------------

def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def data_url(data: bytes, mime: str) -> str:
    return "data:%s;base64,%s" % (mime, b64(data))


def png_dimensions(data: bytes):
    """Return (width, height) from a PNG byte string without PIL."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def mean_abs_l1(a: bytes, b: bytes) -> float:
    """Mean per-byte absolute difference over equal-length RGB24 buffers."""
    if len(a) != len(b) or not a:
        raise ValueError("RGB buffers must be non-empty and equal length")
    total = 0
    for x, y in zip(a, b):
        total += abs(x - y)
    return total / len(a)


def psnr_db(a: bytes, b: bytes) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("RGB buffers must be non-empty and equal length")
    mse = 0
    for x, y in zip(a, b):
        d = x - y
        mse += d * d
    mse /= len(a)
    if mse == 0:
        return 999.0
    return 10.0 * __import__("math").log10(255.0 * 255.0 / mse)


def pcm16_rms(pcm: bytes) -> float:
    if len(pcm) < 2:
        return 0.0
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    if not samples:
        return 0.0
    acc = 0
    for s in samples:
        acc += s * s
    return (acc / len(samples)) ** 0.5


def leaked_directives(text: str):
    return LEAK_RE.findall(text or "")


def parse_sse_frames(raw: bytes):
    """Parse SSE bytes into a list of (event_name, data_obj_or_None).

    Robust to CRLF and multi-line ``data:`` frames. ``[DONE]`` yields a
    ``("done", None)`` tuple; comment/keepalive frames are skipped.
    """
    text = raw.decode("utf-8", errors="replace")
    frames = []
    for block in re.split(r"\r?\n\r?\n", text):
        data_lines = []
        event = None
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
        if not data_lines:
            continue
        payload = "\n".join(data_lines)
        if payload.strip() == "[DONE]":
            frames.append(("done", None))
            continue
        try:
            frames.append((event or "message", json.loads(payload)))
        except json.JSONDecodeError:
            frames.append((event or "message", {"_raw": payload}))
    return frames


def evaluate_gate(checks):
    """Fail-closed gate. A check is a dict with ``status`` in pass/fail.

    ``required=False`` checks are advisory and never fail the gate. A missing
    required check (no record) is a failure because callers append every
    expected check; this function also treats an empty list as failure.
    """
    required = [c for c in checks if c.get("required", True)]
    failed = [c for c in required if c.get("status") != "pass"]
    return {
        "passed": bool(required) and not failed,
        "required_total": len(required),
        "required_passed": len(required) - len(failed),
        "failures": [
            {"ns": c.get("ns"), "name": c.get("name"),
             "detail": c.get("detail")}
            for c in failed
        ],
    }


def vram_growth(before_rows, after_rows, allowed, limit_mib=4096):
    """Diff nvidia-smi snapshots, scoped to the physical GPUs this run owns.

    Returns ``(owned_growth, excluded_growth, stable)``. GPUs outside
    ``allowed`` may belong to concurrent tenants and never affect the gate.
    """
    before = {r.get("index"): r.get("mem_mib", 0) for r in before_rows
              if "index" in r}
    after = {r.get("index"): r.get("mem_mib", 0) for r in after_rows
             if "index" in r}
    all_growth = {i: after.get(i, 0) - before.get(i, 0)
                  for i in set(before) | set(after)}
    owned = {i: d for i, d in all_growth.items() if i in allowed}
    excluded = {i: d for i, d in all_growth.items() if i not in allowed}
    stable = all(d <= limit_mib for d in owned.values())
    return owned, excluded, stable


class ArtifactStore:
    """Reassemble sliced unified artifacts keyed by artifact_id."""

    def __init__(self):
        self.parts = {}
        self.order = []

    def add(self, t, artifact):
        aid = artifact.get("artifact_id") or artifact.get("id") or (
            "art-%d" % len(self.order))
        rec = self.parts.setdefault(aid, {
            "id": aid, "media_type": artifact.get("media_type", ""),
            "mime_type": artifact.get("mime_type", ""),
            "chunks": {}, "total": 1, "first_t": t, "final_t": None,
            "bytes": b"", "sha256": artifact.get("sha256", ""),
            "slot_index": artifact.get("slot_index", -1),
        })
        if artifact.get("media_type"):
            rec["media_type"] = artifact["media_type"]
        if artifact.get("mime_type"):
            rec["mime_type"] = artifact["mime_type"]
        idx = int(artifact.get("index", 0) or 0)
        total = int(artifact.get("total", 1) or 1)
        rec["total"] = max(rec["total"], total)
        data_b64 = artifact.get("data")
        if data_b64:
            rec["chunks"][idx] = base64.b64decode(data_b64)
        if artifact.get("sha256"):
            rec["sha256"] = artifact["sha256"]
        if artifact.get("bytes"):
            rec["declared_bytes"] = int(artifact["bytes"])
        if idx + 1 >= total or total == 1:
            if rec["final_t"] is None:
                rec["final_t"] = t
        if aid not in self.order:
            self.order.append(aid)
        return rec

    def _assembled(self, rec):
        if rec["bytes"]:
            return rec["bytes"]
        if not rec["chunks"]:
            return b""
        if rec["total"] == 1:
            return rec["chunks"].get(0, b"")
        if all(i in rec["chunks"] for i in range(rec["total"])):
            return b"".join(rec["chunks"][i] for i in range(rec["total"]))
        return b""

    def all(self):
        out = []
        for aid in self.order:
            rec = self.parts[aid]
            data = self._assembled(rec)
            out.append({
                "id": aid,
                "media_type": rec["media_type"],
                "mime_type": rec["mime_type"],
                "data": data,
                "first_t": rec["first_t"],
                "final_t": rec["final_t"],
                "sha256": rec["sha256"],
                "slot_index": rec["slot_index"],
            })
        return out

    def of_kind(self, kind):
        # kind: "image" / "video" / "audio"
        return [a for a in self.all() if kind in (a["media_type"] or "")]


# ---------------------------------------------------------------------------
# Minimal stdlib ZMTP/3.1 NULL REQ client (P3b/P3c control plane)
# ---------------------------------------------------------------------------

class ZmqError(RuntimeError):
    pass


class ZmqReq:
    def __init__(self, host, port, timeout=15.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    def _exact(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ZmqError("zmq socket closed mid-greeting")
            buf += chunk
        return buf

    def connect(self):
        self.sock = socket.create_connection((self.host, self.port),
                                             timeout=self.timeout)
        self.sock.settimeout(self.timeout)
        sig = b"\xff" + b"\x00" * 7 + b"\x01\x7f"
        peer_sig = self._exact(10)
        if peer_sig != sig:
            raise ZmqError("bad zmq signature %r" % peer_sig.hex())
        self.sock.sendall(sig)
        rest = (bytes([3, 1]) + b"NULL".ljust(20, b"\x00") + b"\x00"
                + b"\x00" * 31)
        self.sock.sendall(rest)
        peer_rest = self._exact(54)
        if peer_rest[0:2] not in (b"\x03\x00", b"\x03\x01"):
            raise ZmqError("bad zmq version")
        # READY command with Mechanism=NULL and Socket-Type=REQ.
        body = b"\x05READY"
        body += b"\x09Mechanism" + struct.pack(">I", 4) + b"NULL"
        st = b"REQ"
        body += b"\x0bSocket-Type" + struct.pack(">I", len(st)) + st
        self._frame(body, command=True)
        flags, payload = self._frame_recv()
        if not (flags & 0x04) or not payload.startswith(b"\x05READY"):
            raise ZmqError("expected READY, got flags=%x" % flags)

    def _frame(self, payload, more=False, command=False):
        flags = (0x01 if more else 0) | (0x04 if command else 0)
        if len(payload) < 256:
            self.sock.sendall(bytes([flags, len(payload)]) + payload)
        else:
            self.sock.sendall(
                bytes([flags | 0x02]) + struct.pack(">Q", len(payload))
                + payload)

    def _frame_recv(self):
        hdr = self._exact(1)
        flags = hdr[0]
        if flags & 0x02:
            length = struct.unpack(">Q", self._exact(8))[0]
        else:
            length = self._exact(1)[0]
        payload = self._exact(length) if length else b""
        return flags, payload

    def request(self, obj):
        body = json.dumps(obj).encode()
        self._frame(b"", more=True)  # REQ delimiter
        self._frame(body)
        frames = []
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            flags, payload = self._frame_recv()
            frames.append(payload)
            if not (flags & 0x01):
                break
        for payload in frames:
            if payload:
                return json.loads(payload.decode("utf-8"))
        raise ZmqError("empty zmq reply")

    def close(self):
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


# ---------------------------------------------------------------------------
# Raw RFC6455 WebSocket client (stdlib)
# ---------------------------------------------------------------------------

class RawWebSocket:
    def __init__(self, url, timeout=30.0):
        u = urlparse(url)
        self.host = u.hostname
        self.port = u.port or (443 if u.scheme == "wss" else 80)
        self.path = u.path + (("?" + u.query) if u.query else "")
        self.timeout = timeout
        self.sock = socket.create_connection((self.host, self.port),
                                            timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            "GET %s HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\n"
            "Connection: Upgrade\r\nSec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
            % (self.path, self.host, self.port, key)
        ).encode()
        self.sock.sendall(req)
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise OSError("ws handshake closed")
            head += chunk
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise OSError("ws handshake failed: %r" % head[:120])
        accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")
                          .encode()).digest()).decode()
        if accept not in head.decode("latin1", "ignore"):
            raise OSError("ws accept mismatch")
        self.events = []
        self._lock = threading.Lock()
        self._stop = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _recv_n(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise OSError("ws closed")
            buf += chunk
        return buf

    def _read_loop(self):
        frag = b""
        frag_op = None
        while not self._stop:
            try:
                b0, b1 = self._recv_n(2)
            except OSError:
                return
            fin = b0 & 0x80
            opcode = b0 & 0x0F
            masked = b1 & 0x80
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._recv_n(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._recv_n(8))[0]
            mask = self._recv_n(4) if masked else b""
            payload = self._recv_n(length) if length else b""
            if masked:
                payload = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
            if opcode == 9:  # ping -> pong
                self._send_frame(10, payload)
                continue
            if opcode == 8:
                return
            if opcode in (1, 2):
                frag = payload
                frag_op = opcode
            else:
                frag += payload
            if fin:
                if frag_op == 1:
                    try:
                        obj = json.loads(frag.decode("utf-8"))
                    except Exception:
                        obj = {"_raw": frag[:200].decode("utf-8", "replace")}
                    with self._lock:
                        self.events.append((time.perf_counter(), obj))
                frag = b""
                frag_op = None

    def _send_frame(self, opcode, payload):
        header = bytes([0x80 | opcode])
        mask = os.urandom(4)
        n = len(payload)
        if n < 126:
            header += bytes([0x80 | n])
        elif n < 65536:
            header += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            header += bytes([0x80 | 127]) + struct.pack(">Q", n)
        masked = bytes(c ^ mask[i % 4] for i, c in enumerate(payload))
        self.sock.sendall(header + mask + masked)

    def send_json(self, obj):
        self._send_frame(1, json.dumps(obj).encode())

    def send_binary(self, data):
        self._send_frame(2, data)

    def mark(self):
        with self._lock:
            return len(self.events)

    def since(self, mark, types=None, response_id=None):
        with self._lock:
            items = list(self.events[mark:])
        out = []
        for t, ev in items:
            if types and ev.get("type") not in types:
                continue
            if response_id is not None and ev.get("response_id") != response_id:
                continue
            out.append((t, ev))
        return out

    def wait_for(self, predicate, timeout=60.0, after=0, description="event"):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                for t, ev in self.events[after:]:
                    if predicate(ev):
                        return t, ev
            time.sleep(0.05)
        with self._lock:
            recent = [e.get("type") for _, e in self.events[after:]][-12:]
        raise TimeoutError("timed out waiting for %s; recent=%s"
                           % (description, recent))

    def close(self):
        self._stop = True
        try:
            self._send_frame(8, b"\x03\xe8")
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Media verification via ffmpeg/ffprobe
# ---------------------------------------------------------------------------

class Media:
    def __init__(self, ffmpeg=GATE_FFMPEG, ffprobe=GATE_FFPROBE):
        self.ffmpeg = shutil.which(ffmpeg) or ffmpeg
        self.ffprobe = shutil.which(ffprobe) or ffprobe

    def run(self, args, timeout=300, check=True):
        proc = subprocess.run(args, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=timeout)
        if check and proc.returncode != 0:
            raise RuntimeError("command failed %s: %s"
                               % (args[0], proc.stderr.decode("utf-8", "replace")[-800:]))
        return proc

    def probe(self, path):
        proc = self.run([self.ffprobe, "-v", "error", "-print_format", "json",
                         "-show_format", "-show_streams", str(path)])
        return json.loads(proc.stdout.decode("utf-8"))

    def video_streams(self, path):
        info = self.probe(path)
        v = next((s for s in info.get("streams", [])
                  if s.get("codec_type") == "video"), None)
        a = next((s for s in info.get("streams", [])
                  if s.get("codec_type") == "audio"), None)
        return info, v, a

    def raw_frame(self, path, width, height, select=None, cover=False,
                  timeout=180):
        scale_vf = "scale=%d:%d" % (width, height)
        if cover:
            scale_vf = ("scale=%d:%d:force_original_aspect_ratio=increase,"
                        "crop=%d:%d" % (width, height, width, height))
        args = [self.ffmpeg, "-nostdin", "-v", "error"]
        if select is None:
            args += ["-i", str(path), "-frames:v", "1", "-vf", scale_vf,
                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
            return self.run(args, timeout=timeout).stdout
        vf = "select=eq(n\\,%d),%s" % (select, scale_vf)
        frame_bytes = width * height * 3
        try:
            proc = self.run(
                args + ["-i", str(path), "-vf", vf, "-vsync", "0",
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt",
                        "rgb24", "-"],
                timeout=timeout,
            )
            if len(proc.stdout) == frame_bytes:
                return proc.stdout
        except RuntimeError:
            pass
        # Fallback when select drops the terminal frame or header nb_frames
        # exceeds decoded frames: decode stream and slice requested index.
        proc = self.run(
            args + ["-i", str(path), "-vf", scale_vf,
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            timeout=timeout,
        )
        n_frames = len(proc.stdout) // frame_bytes
        if n_frames <= 0:
            raise RuntimeError("no video frames decoded from %s" % path)
        idx = min(max(select, 0), n_frames - 1)
        return proc.stdout[idx * frame_bytes:(idx + 1) * frame_bytes]

    def frame_count(self, path):
        info, v, _ = self.video_streams(path)
        if v and v.get("nb_frames") and str(v["nb_frames"]).isdigit():
            return int(v["nb_frames"])
        proc = self.run([self.ffprobe, "-v", "error", "-count_frames",
                         "-select_streams", "v:0", "-show_entries",
                         "stream=nb_read_frames", "-of", "json", str(path)])
        data = json.loads(proc.stdout.decode())
        return int(data["streams"][0]["nb_read_frames"])

    def is_non_solid(self, path_or_bytes, width=256, height=256):
        if isinstance(path_or_bytes, (bytes, bytearray)):
            p = Path("/tmp/w123-2/_solid_check.png")
            p.write_bytes(bytes(path_or_bytes))
            path = p
        else:
            path = path_or_bytes
        rgb = self.raw_frame(path, width, height)
        if len(rgb) < width * height * 3:
            return False, 0.0
        mean = sum(rgb) / len(rgb)
        var = sum((c - mean) ** 2 for c in rgb) / len(rgb)
        return var ** 0.5 > 5.0, var ** 0.5


# ---------------------------------------------------------------------------
# HTTP client + SSE trace
# ---------------------------------------------------------------------------

class Http:
    def __init__(self, base_url, timeout=1800, api_key=None):
        u = urlparse(base_url)
        self.host = u.hostname
        self.port = u.port or 80
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key

    def _conn(self, timeout=None):
        return http.client.HTTPConnection(self.host, self.port,
                                          timeout=timeout or self.timeout)

    def request(self, method, path, body=None, headers=None, timeout=None,
                raw_body=None):
        data = None
        hdrs = dict(headers or {})
        if raw_body is not None:
            data = raw_body
        elif body is not None:
            data = json.dumps(body).encode()
            hdrs.setdefault("Content-Type", "application/json")
        if self.api_key:
            hdrs["Authorization"] = "Bearer " + self.api_key
        conn = self._conn(timeout)
        try:
            conn.request(method, path, body=data, headers=hdrs)
            resp = conn.getresponse()
            payload = resp.read()
            return resp.status, dict(resp.getheaders()), payload
        finally:
            conn.close()

    def get(self, path, timeout=30):
        return self.request("GET", path, timeout=timeout)

    def post_json(self, path, body, timeout=None):
        return self.request("POST", path, body=body, timeout=timeout)

    def post_sse(self, path, body, timeout=1800, on_event=None):
        """Stream an SSE response. Returns (status, headers, Trace)."""
        hdrs = {"Accept": "text/event-stream"}
        if self.api_key:
            hdrs["Authorization"] = "Bearer " + self.api_key
        conn = self._conn(timeout)
        start = time.perf_counter()
        conn.request("POST", path, body=json.dumps(body).encode(),
                     headers={**hdrs, "Content-Type": "application/json"})
        resp = conn.getresponse()
        trace = SSETrace(start=start)
        trace.status = resp.status
        trace.headers = dict(resp.getheaders())
        if resp.status != 200:
            trace.raw = resp.read()
            conn.close()
            return resp.status, trace.headers, trace
        buf = b""
        try:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                buf += chunk.replace(b"\r\n", b"\n")
                while b"\n\n" in buf:
                    block, buf = buf.split(b"\n\n", 1)
                    for _ev, obj in parse_sse_frames(block):
                        trace.handle(time.perf_counter() - start, obj, on_event)
            if buf.strip():
                for _ev, obj in parse_sse_frames(buf):
                    trace.handle(time.perf_counter() - start, obj, on_event)
        finally:
            conn.close()
        trace.finished_at = time.perf_counter() - start
        return resp.status, trace.headers, trace

    def render(self, body, timeout=1800):
        """POST /v1/visual/render returning (status, headers, bytes)."""
        return self.request("POST", "/v1/visual/render", body=body,
                            timeout=timeout)


class SSETrace:
    def __init__(self, start):
        self.start = start
        self.status = 0
        self.headers = {}
        self.raw = b""
        self.events = []          # (t, frame)
        self.unified = []         # (t, unified)
        self.content_parts = []
        self.artifacts = ArtifactStore()
        self.slots = []
        self.first_content_t = None
        self.first_audio_t = None
        self.first_audio_rate = None
        self.terminal = None
        self.error = None
        self.finished_at = None

    def handle(self, t, obj, on_event=None):
        self.events.append((t, obj))
        if not isinstance(obj, dict):
            return
        if "error" in obj and isinstance(obj["error"], dict):
            self.error = obj["error"]
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if piece:
                if self.first_content_t is None:
                    self.first_content_t = t
                self.content_parts.append(piece)
        uni = obj.get("unified")
        if isinstance(uni, dict):
            self.unified.append((t, uni))
            kind = uni.get("kind")
            if kind == "visual_slot":
                self.slots.append((t, uni))
            if kind == "artifact":
                art = uni.get("artifact") or {}
                self.artifacts.add(t, art)
                mt = art.get("media_type", "")
                if "audio" in mt and self.first_audio_t is None and art.get("data"):
                    self.first_audio_t = t
                    self.first_audio_rate = art.get("sample_rate")
            if kind in ("complete", "error", "cancelled"):
                self.terminal = (t, uni)
            if kind == "leg_error" and not self.error:
                self.error = {"message": uni.get("error", "leg_error"),
                              "code": "leg_error"}
        if on_event:
            on_event(t, obj)

    @property
    def content(self):
        return "".join(self.content_parts)


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------

class FlagshipSuite:
    def __init__(self, args):
        self.args = args
        self.http = Http(args.base_url, timeout=args.timeout,
                         api_key=args.api_key)
        self.media = Media(args.ffmpeg, args.ffprobe)
        self.out = Path(args.out_dir)
        self.media_dir = self.out / "media"
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.checks = []
        self.ns_data = {}
        self.started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.wall_start = time.perf_counter()
        self._gpu_before = self._gpu_snapshot()

    # -- reporting ---------------------------------------------------------
    def check(self, ns, name, ok, value=None, threshold=None, detail="",
              required=True):
        rec = {
            "ns": ns, "name": name,
            "status": "pass" if ok else "fail",
            "required": required, "value": value,
            "threshold": threshold, "detail": str(detail)[:600],
        }
        self.checks.append(rec)
        flag = "PASS" if ok else ("FAIL" if required else "WARN")
        print("  [%s] %s %s %s" % (flag, ns, name,
                                   ("-> " + str(value)) if value is not None else ""),
              flush=True)
        return ok

    def ns_bucket(self, ns):
        return self.ns_data.setdefault(ns, {"checks": [], "metrics": {},
                                           "artifacts": []})

    def save_artifact(self, ns, name, data, ext):
        path = self.media_dir / ("%s-%s.%s" % (ns.lower(), name, ext))
        path.write_bytes(data)
        rec = {"name": name, "path": str(path), "bytes": len(data),
               "sha256": sha256_hex(data)}
        self.ns_bucket(ns)["artifacts"].append(rec)
        return path

    def _gpu_snapshot(self):
        try:
            proc = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=30)
            rows = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 3:
                    rows.append({"index": int(parts[0]),
                                 "mem_mib": int(parts[1]),
                                 "util_pct": int(parts[2])})
            return rows
        except Exception as e:  # pragma: no cover - environment dependent
            return [{"error": str(e)}]

    def health(self):
        status, _h, raw = self.http.get("/health", timeout=10)
        try:
            return status, json.loads(raw.decode())
        except Exception:
            return status, {}

    def wait_idle(self, timeout=90.0, interval=0.25):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            st, h = self.health()
            last = h
            if st == 200 and h.get("in_flight", 0) == 0 and not h.get("draining"):
                return h
            time.sleep(interval)
        return last or {}

    # -- fixtures ----------------------------------------------------------
    def tts_to_wav16(self, text, name, voice="vivian"):
        status, _h, raw = self.http.post_json(
            "/v1/audio/speech",
            {"model": self.args.model, "input": text, "voice": voice,
             "response_format": "wav"}, timeout=180)
        if status != 200 or not raw.startswith(b"RIFF"):
            raise RuntimeError("TTS fixture failed status=%s body=%r"
                               % (status, raw[:200]))
        wav24 = self.media_dir / ("%s-24k.wav" % name)
        wav16 = self.media_dir / ("%s-16k.wav" % name)
        wav24.write_bytes(raw)
        self.media.run([self.media.ffmpeg, "-y", "-v", "error", "-i",
                        str(wav24), "-ar", "16000", "-ac", "1",
                        "-c:a", "pcm_s16le", str(wav16)])
        with wave.open(str(wav16), "rb") as w:
            pcm = w.readframes(w.getnframes())
        return wav16, pcm

    def make_video_fixture(self):
        candidate = Path(self.args.video_fixture) if self.args.video_fixture \
            else Path(self.args.src_root) / (
                "benchmarks/video-temporal-clean/fixtures/motion-clean.mp4")
        if candidate.exists():
            return candidate
        out = self.media_dir / "ns05-generated-motion.mp4"
        self.media.run([self.media.ffmpeg, "-y", "-v", "error",
                        "-f", "lavfi", "-i",
                        "testsrc2=size=320x240:rate=16:duration=3",
                        "-pix_fmt", "yuv420p", str(out)], timeout=120)
        return out

    def make_image(self, name, size, color):
        out = self.media_dir / ("%s.png" % name)
        w, h = size.split("x")
        self.media.run([self.media.ffmpeg, "-y", "-v", "error",
                        "-f", "lavfi", "-i",
                        "color=c=%s:s=%sx%s" % (color, w, h),
                        "-vf", "drawbox=x=40:y=40:w=%d:h=%d:color=white:t=12"
                        % (int(w) // 3, int(h) // 3),
                        "-frames:v", "1", str(out)], timeout=120)
        return out

    # -- NS-01 -------------------------------------------------------------
    def ns01(self):
        ns = "NS-01"
        b = self.ns_bucket(ns)
        body = {
            "model": self.args.model, "stream": True,
            "temperature": 0, "seed": 42, "max_tokens": 768,
            "session_id": "w123-2-ns01", "session_history": True,
            "modalities": ["text", "image", "video", "audio"],
            "narrative": {"enabled": True, "visual_mode": "auto",
                          "max_slots": 2, "allow_text_only": True,
                          "continuity_mode": "i2v_chain"},
            "image": {"size": "1024x1024", "output_format": "png"},
            "video": {"size": "704x480", "num_frames": 29, "fps": 16},
            "audio": {"stream": True, "voice": "vivian", "format": "wav",
                      "sample_rate": 24000},
            "messages": [{"role": "user", "content": NS01_PROMPT}],
        }
        t0 = time.perf_counter()
        status, headers, tr = self.http.post_sse(
            "/v1/chat/completions", body, timeout=self.args.timeout)
        wall = (time.perf_counter() - t0) * 1000
        b["metrics"]["wall_ms"] = wall
        self.check(ns, "http_200_sse", status == 200, value=status)
        self.check(ns, "terminal_or_no_error",
                   tr.error is None and tr.terminal is not None,
                   detail=json.dumps(tr.error or tr.terminal, ensure_ascii=False)[:300])
        ttft = (tr.first_content_t or 0) * 1000
        ttfa = (tr.first_audio_t or 0) * 1000
        b["metrics"].update({"ttft_ms": ttft, "ttfa_ms": ttfa,
                              "finish_ms": (tr.finished_at or 0) * 1000})
        self.check(ns, "ttft_recorded", tr.first_content_t is not None,
                   value=round(ttft, 1), threshold="recorded")
        self.check(ns, "ttfa_first_24k_pcm", tr.first_audio_t is not None,
                   value=round(ttfa, 1), threshold="recorded",
                   detail="sample_rate=%s" % tr.first_audio_rate)
        # Leaked directive tags.
        leaks = leaked_directives(tr.content)
        self.check(ns, "zero_leaked_directive_tags", len(leaks) == 0,
                   value=len(leaks), detail=tr.content[:200])
        # Artifacts.
        images = tr.artifacts.of_kind("image")
        videos = tr.artifacts.of_kind("video")
        audios = tr.artifacts.of_kind("audio")
        self.check(ns, "slot0_image_present", len(images) >= 1,
                   value=len(images))
        self.check(ns, "slot1_video_present", len(videos) >= 1,
                   value=len(videos))
        self.check(ns, "streaming_audio_chunks", len(audios) >= 1,
                   value=len(audios))
        slot0 = images[0] if images else None
        slot1 = videos[0] if videos else None
        if slot0 and slot0["data"]:
            p = self.save_artifact(ns, "slot0", slot0["data"], "png")
            dims = png_dimensions(slot0["data"])
            self.check(ns, "slot0_png_valid_1024", dims is not None
                       and dims[0] >= 1024 and dims[1] >= 1024,
                       value=dims, detail=str(p))
            solid, std = self.media.is_non_solid(p)
            self.check(ns, "slot0_png_non_solid", solid, value=round(std, 2))
            b["slot0_path"] = str(p)
        if slot1 and slot1["data"]:
            p = self.save_artifact(ns, "slot1", slot1["data"], "mp4")
            self._verify_video_anchor(ns, "slot1_i2v", p,
                                      Path(b.get("slot0_path", "")),
                                      expect_audio=True)
        # Audio PCM assembly + non-silence.
        pcm = b"".join(a["data"] for a in audios if a["data"])
        if pcm:
            ap = self.save_artifact(ns, "audio", pcm, "pcm")
            rms = pcm16_rms(pcm)
            self.check(ns, "audio_pcm_non_silent_24k", rms > 200,
                       value=round(rms, 1), detail=str(ap))
        # Anchor metadata from visual_slot events.
        anchor_events = [u for _t, u in tr.unified
                         if u.get("kind") == "visual_slot"]
        b["metrics"]["slot_events"] = [
            {"slot_index": u.get("slot_index"),
             "media_type": u.get("media_type"),
             "anchor_slot_index": u.get("anchor_slot_index"),
             "continuity_mode": u.get("continuity_mode")}
            for u in anchor_events]
        chained = any(u.get("anchor_slot_index") == 0
                      for _t, u in tr.unified
                      if u.get("kind") == "visual_slot")
        self.check(ns, "i2v_chain_anchor_to_slot0", chained,
                   detail=json.dumps(b["metrics"]["slot_events"],
                                     ensure_ascii=False)[:400],
                   required=bool(slot1))
        return tr

    def _verify_video_anchor(self, ns, name, video_path, anchor_png,
                             expect_audio=True):
        """Validate MP4 container, H.264 + optional AAC 32k stereo, PSNR/motion."""
        info, v, a = self.media.video_streams(video_path)
        ok_codec = v is not None and v.get("codec_name") == "h264"
        self.check(ns, name + "_h264", ok_codec,
                   value=(v or {}).get("codec_name"))
        if expect_audio:
            ok_a = (a is not None and a.get("codec_name") == "aac"
                    and int(a.get("sample_rate", 0)) == 32000
                    and int(a.get("channels", 0)) == 2)
            self.check(ns, name + "_aac_32k_stereo", ok_a,
                       value=None if not a else {
                           "codec": a.get("codec_name"),
                           "sr": a.get("sample_rate"),
                           "ch": a.get("channels")})
        try:
            n = self.media.frame_count(video_path)
        except Exception:
            n = 0
        self.check(ns, name + "_has_frames", n >= 2, value=n)
        # First-frame PSNR vs anchor. The project's frozen NS-02 quality
        # metric evaluates on a downscaled center-covered RGB canvas
        # (center-cover-64x40-rgb8-...-v1) because full-res PSNR is dominated
        # by high-frequency detail the denoiser regenerates. Gate on an
        # aspect-matched 128-long-edge canvas; record native PSNR as well.
        if anchor_png and Path(anchor_png).exists() and v:
            w = int(v.get("width", 512))
            h = int(v.get("height", 288))
            try:
                vf0 = self.media.raw_frame(video_path, w, h)
                af0 = self.media.raw_frame(anchor_png, w, h, cover=True)
                psnr_native = psnr_db(vf0, af0)
                ew = 128
                eh = max(1, round(128 * h / w))
                vfe = self.media.raw_frame(video_path, ew, eh)
                afe = self.media.raw_frame(anchor_png, ew, eh, cover=True)
                psnr_eval = psnr_db(vfe, afe)
                self.check(ns, name + "_first_frame_psnr_24db",
                           psnr_eval >= GATE_FIRST_FRAME_PSNR_DB,
                           value=round(psnr_eval, 2),
                           threshold=GATE_FIRST_FRAME_PSNR_DB,
                           detail="eval=%dx%d native=%.2f"
                                  % (ew, eh, psnr_native))
            except Exception as e:
                self.check(ns, name + "_first_frame_psnr_24db", False,
                           detail=repr(e))
        # Motion L1 between first and last decoded frame at native res.
        if v and n >= 2:
            w = int(v.get("width", 512))
            h = int(v.get("height", 288))
            try:
                f0 = self.media.raw_frame(video_path, w, h)
                fl = self.media.raw_frame(video_path, w, h, select=n - 1)
                motion = mean_abs_l1(f0, fl)
                self.check(ns, name + "_motion_l1_12",
                           motion >= GATE_MOTION_L1,
                           value=round(motion, 2),
                           threshold=GATE_MOTION_L1)
            except Exception as e:
                self.check(ns, name + "_motion_l1_12", False, detail=repr(e))

    # -- NS-02 -------------------------------------------------------------
    def ns02(self, ns01_trace):
        ns = "NS-02"
        b = self.ns_bucket(ns)
        images = ns01_trace.artifacts.of_kind("image") if ns01_trace else []
        anchor = None
        if images and images[0]["data"]:
            anchor = images[0]["data"]
        if anchor is None:
            # Fallback: generate a real source so NS-02 still runs.
            p = self.make_image("ns02-fallback-source", "512x288", "0x224466")
            anchor = p.read_bytes()
        anchor_url = data_url(anchor, "image/png")

        # Main I2V render.
        body = {"kind": "video", "prompt": NS02_MOTION_PROMPT,
                "size": "512x288", "steps": 20, "num_frames": 29, "fps": 16,
                "guidance_scale": 5.0, "seed": 42, "image": anchor_url}
        t0 = time.perf_counter()
        st, hdr, raw = self.http.render(body, timeout=self.args.timeout)
        ms = (time.perf_counter() - t0) * 1000
        b["metrics"]["main_i2v_ms"] = ms
        is_mp4 = st == 200 and len(raw) > 12 and raw[4:8] == b"ftyp"
        self.check(ns, "main_i2v_200", is_mp4, value=st,
                   detail=hdr.get("Content-Type", ""))
        if st == 200:
            p = self.save_artifact(ns, "main-i2v", raw, "mp4")
            slot0_path = self.media_dir / "ns-01-slot0.png"
            self._verify_video_anchor(ns, "main_i2v", p, slot0_path)

        # Aspect-ratio matrix: 16:9, 9:16, 1:1.
        cases = [("16x9", "512x288", "0x335577", "512x288"),
                 ("9x16", "288x512", "0x775533", "288x512"),
                 ("1x1", "512x512", "0x447755", "512x512")]
        for label, src_size, color, out_size in cases:
            src = self.make_image("ns02-src-%s" % label, src_size, color)
            sraw = src.read_bytes()
            rb = {"kind": "video", "prompt": "slow motion, subtle change",
                  "size": out_size, "steps": 6, "num_frames": 13, "fps": 16,
                  "seed": 7, "image": data_url(sraw, "image/png")}
            st2, _h2, raw2 = self.http.render(rb, timeout=self.args.timeout)
            ok = st2 == 200 and raw2[4:8] == b"ftyp"
            self.check(ns, "ratio_%s_valid_mp4" % label, ok, value=st2,
                       detail=raw2[:16].hex())
            if ok:
                vp = self.save_artifact(ns, "ratio-%s" % label, raw2, "mp4")
                try:
                    _info, v, _a = self.media.video_streams(vp)
                    self.check(ns, "ratio_%s_dimensions" % label,
                               int(v["width"]) == int(out_size.split("x")[0])
                               and int(v["height"]) == int(out_size.split("x")[1]),
                               value="%sx%s" % (v.get("width"), v.get("height")))
                except Exception as e:
                    self.check(ns, "ratio_%s_dimensions" % label, False,
                               detail=repr(e))

        # Mid-render abort + immediate retry.
        rid = "w1232-ns02-abort-%d" % (int(time.time()) % 100000)
        long_body = {"kind": "video",
                     "prompt": "very detailed slow cinematic motion across a "
                               "large scene with many moving elements",
                     "size": "512x288", "steps": 24, "num_frames": 29,
                     "fps": 16, "guidance_scale": 5.0, "seed": 99,
                     "image": anchor_url, "request_id": rid}
        result = {}

        def run_render():
            try:
                result["status"], result["headers"], result["raw"] = \
                    self.http.render(long_body, timeout=300)
            except Exception as e:
                result["error"] = repr(e)

        th = threading.Thread(target=run_render, daemon=True)
        th.start()
        # Wait until the server reports an in-flight request.
        deadline = time.time() + 30
        seen_busy = False
        while time.time() < deadline:
            _s, h = self.health()
            if h.get("in_flight", 0) >= 1:
                seen_busy = True
                break
            time.sleep(0.1)
        time.sleep(0.4)  # let denoise enter the long steps
        ab_t0 = time.perf_counter()
        ast, _ah, araw = self.http.post_json(
            "/abort", {"request_id": rid}, timeout=15)
        abort_http_ms = (time.perf_counter() - ab_t0) * 1000
        self.check(ns, "abort_http_200", ast == 200, value=ast,
                   detail=araw[:120].decode("utf-8", "replace"))
        idle = self.wait_idle(timeout=15, interval=0.05)
        cancel_ms = (time.perf_counter() - ab_t0) * 1000
        self.check(ns, "abort_seen_inflight", seen_busy, required=True)
        self.check(ns, "cancel_under_1s_inflight_zero",
                   cancel_ms < GATE_ABORT_CANCEL_MS
                   and idle.get("in_flight") == 0,
                   value=round(cancel_ms, 1), threshold=GATE_ABORT_CANCEL_MS,
                   detail="abort_http_ms=%.1f idle=%s"
                          % (abort_http_ms, idle))
        th.join(timeout=60)
        # Client-visible cancellation latency: /abort -> the render HTTP call
        # terminates with the abort status. This is the user-facing <1s gate.
        terminate_ms = (time.perf_counter() - ab_t0) * 1000
        aborted_status = result.get("status")
        self.check(ns, "abort_terminates_render_under_1s",
                   terminate_ms < GATE_ABORT_CANCEL_MS
                   and aborted_status is not None
                   and aborted_status != 200,
                   value=round(terminate_ms, 1),
                   threshold=GATE_ABORT_CANCEL_MS,
                   detail="status=%s error=%s"
                          % (aborted_status, result.get("error", ""))[:200])
        # The cancelled render must be terminated as an error (not a 200 that
        # raced the abort); the coordinator releases the request promptly.
        self.check(ns, "aborted_render_terminated_non200",
                   aborted_status is not None and aborted_status != 200,
                   value=aborted_status, detail=result.get("error", ""))
        # Immediate retry must succeed.
        retry_id = "w1232-ns02-retry-%d" % (int(time.time()) % 100000)
        retry_body = dict(long_body)
        retry_body["request_id"] = retry_id
        retry_body["steps"] = 8
        retry_body["seed"] = 123
        st3, _h3, raw3 = self.http.render(retry_body, timeout=self.args.timeout)
        self.check(ns, "immediate_retry_200_mp4",
                   st3 == 200 and raw3[4:8] == b"ftyp", value=st3)
        if st3 == 200:
            self.save_artifact(ns, "abort-retry", raw3, "mp4")
        self.wait_idle()

    # -- NS-03 -------------------------------------------------------------
    def _routing_request(self, ns, name, prompt, session_id, history=False,
                         max_tokens=384):
        body = {
            "model": self.args.model, "stream": True,
            "temperature": 0, "seed": 11, "max_tokens": max_tokens,
            "session_id": session_id, "session_history": history,
            "modalities": ["text", "image", "video"],
            "narrative": {"enabled": True, "visual_mode": "auto",
                          "max_slots": 3, "allow_text_only": True},
            "messages": [{"role": "user", "content": prompt}],
        }
        st, _h, tr = self.http.post_sse(
            "/v1/chat/completions", body, timeout=self.args.timeout)
        imgs = tr.artifacts.of_kind("image")
        vids = tr.artifacts.of_kind("video")
        self.check(ns, name + "_http", st == 200, value=st)
        return tr, len(imgs), len(vids)

    def ns03(self):
        ns = "NS-03"
        # 1) pure math/code -> 0 visuals
        tr, ni, nv = self._routing_request(
            ns, "text_math", NS03_TEXT_PROMPT, "w123-2-ns03-text")
        self.check(ns, "text_zero_image", ni == 0, value=ni)
        self.check(ns, "text_zero_video", nv == 0, value=nv)
        self.check(ns, "text_has_answer", len(tr.content.strip()) > 40,
                   value=len(tr.content))

        # 2) static diagram -> 1 PNG, 0 video
        tr, ni, nv = self._routing_request(
            ns, "static_diagram", NS03_STATIC_PROMPT, "w123-2-ns03-static")
        self.check(ns, "static_one_image", ni >= 1, value=ni)
        self.check(ns, "static_zero_video", nv == 0, value=nv)
        imgs = tr.artifacts.of_kind("image")
        if imgs and imgs[0]["data"]:
            p = self.save_artifact(ns, "static", imgs[0]["data"], "png")
            dims = png_dimensions(imgs[0]["data"])
            self.check(ns, "static_png_valid", dims is not None, value=dims)
            solid, std = self.media.is_non_solid(p)
            self.check(ns, "static_png_non_solid", solid, value=round(std, 2))

        # 3) dynamic process -> PNG + real video
        tr, ni, nv = self._routing_request(
            ns, "dynamic_process", NS03_DYNAMIC_PROMPT, "w123-2-ns03-dynamic")
        self.check(ns, "dynamic_image_present", ni >= 1, value=ni)
        self.check(ns, "dynamic_video_present", nv >= 1, value=nv)
        vids = tr.artifacts.of_kind("video")
        if vids and vids[0]["data"]:
            p = self.save_artifact(ns, "dynamic", vids[0]["data"], "mp4")
            try:
                _i, v, _a = self.media.video_streams(p)
                self.check(ns, "dynamic_mp4_h264",
                           v and v.get("codec_name") == "h264",
                           value=(v or {}).get("codec_name"))
            except Exception as e:
                self.check(ns, "dynamic_mp4_h264", False, detail=repr(e))

        # 4) multi-turn follow-up with session -> 0 visuals + context accuracy
        sid = "w123-2-ns03-followup"
        t1, _i1, _v1 = self._routing_request(
            ns, "followup_setup", NS03_FOLLOWUP_SETUP, sid, history=True)
        t2, ni2, nv2 = self._routing_request(
            ns, "followup_ask", NS03_FOLLOWUP_ASK, sid, history=True)
        self.check(ns, "followup_zero_image", ni2 == 0, value=ni2)
        self.check(ns, "followup_zero_video", nv2 == 0, value=nv2)
        answer = t2.content
        self.check(ns, "followup_context_accurate",
                   "427" in answer or "蓝鹦鹉" in answer,
                   value=answer.strip()[:160],
                   detail="setup_len=%d" % len(t1.content))

    # -- NS-04 -------------------------------------------------------------
    def ns04(self):
        ns = "NS-04"
        b = self.ns_bucket(ns)
        # Real speech clips via the TTS stage. One continuous sentence avoids
        # internal TTS pauses that can make server VAD commit early.
        _wav_a, pcm_a = self.tts_to_wav16(
            "Tell me a long detailed story about a brave little robot.",
            "ns04-question")
        _wav_b, pcm_b = self.tts_to_wav16(
            "Stop. Tell me the capital of France.", "ns04-barge")
        b["metrics"]["question_pcm_bytes"] = len(pcm_a)
        b["metrics"]["barge_pcm_bytes"] = len(pcm_b)

        ws_url = self.args.realtime_url
        sep = "&" if "?" in ws_url else "?"
        ws_url = ("%s%sintent=transcription&model=%s"
                  % (ws_url, sep, self.args.model))
        ws = RawWebSocket(ws_url, timeout=60)
        diag = []
        try:
            ws.send_json({"type": "session.update", "session": {
                "input_audio_format": "pcm16",
                "turn_detection": {"type": "server_vad", "silence_ms": 1000},
                "max_new_tokens": 220,
                "audio_output": {"voice": "vivian", "playback_ack": True}}})
            _t, upd = ws.wait_for(
                lambda e: e.get("type") == "transcription_session.updated",
                timeout=15, description="session.updated")
            self.check(ns, "session_updated", bool(upd))

            chunk = 3200  # 100 ms of 16 kHz mono PCM16
            end_silence = b"\x00" * (16000 * 2 * 13 // 10)  # 1.3 s

            def stream_pcm(pcm):
                for i in range(0, len(pcm), chunk):
                    ws.send_json({"type": "input_audio_buffer.append",
                                  "audio": b64(pcm[i:i + chunk])})
                    time.sleep(len(pcm[i:i + chunk]) / 32000.0)

            # Stream question at real-time pace, then close the segment.
            stream_pcm(pcm_a)
            ws.send_json({"type": "input_audio_buffer.append",
                          "audio": b64(end_silence)})

            _t, done = ws.wait_for(
                lambda e: e.get("type") == "transcription.completed",
                timeout=90, description="transcription.completed")
            transcript = done.get("text", "")
            self.check(ns, "asr_transcription_nonempty",
                       len(transcript.strip()) >= 3,
                       value=transcript[:160])
            b["metrics"]["transcript"] = transcript

            # Wait for the first spoken reply audio and let it be audible.
            _t, ad = ws.wait_for(
                lambda e: e.get("type") == "audio.delta",
                timeout=60, description="first audio.delta")
            r1 = ad.get("response_id")
            self.check(ns, "reply_audio_delta_pcm16",
                       ad.get("format") == "pcm16"
                       and int(ad.get("sample_rate", 0)) == 24000
                       and bool(ad.get("audio")),
                       value={"rid": r1, "sr": ad.get("sample_rate")})
            # Ensure the reply is actively streaming before barging in.
            deadline = time.time() + 4
            audio_chunks = 0
            while time.time() < deadline:
                if ws.since(0, types=["audio.delta"], response_id=r1):
                    audio_chunks = len(
                        ws.since(0, types=["audio.delta"], response_id=r1))
                if audio_chunks >= 8:
                    break
                time.sleep(0.1)

            # Playback ACK for the current text cursor (advisory contract).
            # The proven client takes the cursor from audio.delta text_cursor
            # values rather than character offsets of text deltas.
            ack_cursor = 0
            for _t2, ev in ws.since(0, types=["audio.delta"],
                                     response_id=r1):
                try:
                    ack_cursor = max(ack_cursor,
                                     int(ev.get("text_cursor", 0) or 0))
                except (TypeError, ValueError):
                    pass
            if ack_cursor <= 0:
                for _t2, ev in ws.since(0, types=["response.text.delta"],
                                         response_id=r1):
                    ack_cursor = max(ack_cursor,
                                     int(ev.get("text_cursor", 0) or 0))
            ws.send_json({"type": "output_audio_buffer.playback_ack",
                          "response_id": r1, "text_cursor": ack_cursor})
            ack_event = None
            try:
                _ta, ack_event = ws.wait_for(
                    lambda e: e.get("type") == "response.playback_ack"
                    and e.get("response_id") == r1,
                    timeout=8, description="playback_ack")
                ack_ok = True
            except TimeoutError:
                ack_ok = False
            self.check(ns, "playback_ack_roundtrip", ack_ok,
                       value="cursor=%d" % ack_cursor, required=False,
                       detail=json.dumps(ack_event, ensure_ascii=False)[:200]
                       if ack_event else "")

            # Barge-in: stream the interrupting speech while concurrently
            # waiting for the server cancellation (proven harness pattern).
            mark = ws.mark()
            barge_done = threading.Event()

            def stream_barge():
                stream_pcm(pcm_b)
                ws.send_json({"type": "input_audio_buffer.append",
                              "audio": b64(end_silence)})
                barge_done.set()

            bt = threading.Thread(target=stream_barge, daemon=True)
            bt.start()
            cancel = None
            speech_started = None
            try:
                _t, cancel = ws.wait_for(
                    lambda e: e.get("type") == "response.cancelled"
                    and e.get("response_id") == r1,
                    timeout=12, after=mark, description="barge cancel")
            except TimeoutError:
                try:
                    _t, speech_started = ws.wait_for(
                        lambda e: e.get("type")
                        == "input_audio_buffer.speech_started",
                        timeout=2, after=mark,
                        description="speech_started")
                except TimeoutError:
                    speech_started = None
            barge_done.wait(timeout=15)
            bt.join(timeout=5)
            for _t2, ev in ws.events:
                if _t2 >= (time.perf_counter() - 40):
                    diag.append(ev.get("type"))
            self.check(ns, "barge_in_cancels_old_response",
                       cancel is not None
                       and cancel.get("reason") == "barge_in",
                       value=(cancel or {}).get("reason")
                       if cancel else None,
                       detail=json.dumps(
                           {"cancel": cancel,
                            "speech_started": speech_started,
                            "recent_types": diag[-25:]},
                           ensure_ascii=False)[:500])
            if cancel is not None:
                self.check(ns, "barge_history_recorded",
                          cancel.get("history_recorded") is True,
                          value=cancel.get("history_recorded"),
                          detail="text_cursor=%s"
                                 % cancel.get("text_cursor"))
            if cancel is None:
                # No cancellation: still try to collect the new turn so the
                # report shows how far the duplex flow got.
                self.check(ns, "new_reply_audio_after_barge", False,
                           value="no-cancel")
                return

            # New reply after barge.
            _t, ad2 = ws.wait_for(
                lambda e: e.get("type") == "audio.delta"
                and e.get("response_id") != r1,
                timeout=60, after=mark, description="post-barge audio")
            r2 = ad2.get("response_id")
            self.check(ns, "new_reply_audio_after_barge", bool(r2) and r2 != r1,
                       value=r2)
            pcm2 = bytearray()
            for _t2, ev in ws.since(mark, types=["audio.delta"],
                                     response_id=r2):
                pcm2.extend(base64.b64decode(ev.get("audio", "")))
            if ad2.get("audio"):
                pcm2.extend(base64.b64decode(ad2["audio"]))
            rms = pcm16_rms(bytes(pcm2))
            self.check(ns, "new_reply_audio_non_silent", rms > 200,
                       value=round(rms, 1), required=False)
            ws.wait_for(lambda e: e.get("type") == "response.completed"
                        and e.get("response_id") == r2,
                        timeout=60, after=mark, description="r2 completed")
            self.check(ns, "new_response_completed", True)
        finally:
            ws.close()
        self.wait_idle()

    # -- NS-05 -------------------------------------------------------------
    def ns05(self):
        ns = "NS-05"
        fixture = self.make_video_fixture()
        vbytes = fixture.read_bytes()
        self.check(ns, "real_mp4_fixture", vbytes[4:8] == b"ftyp",
                   value=str(fixture), required=True)
        body = {
            "model": self.args.model, "stream": True,
            "temperature": 0, "max_tokens": 320,
            "session_id": "w123-2-ns05", "session_history": True,
            "modalities": ["text"],
            "messages": [{"role": "user", "content": [
                {"type": "video_url",
                 "video_url": {"url": data_url(vbytes, "video/mp4"),
                               "frame_selection": {"policy": "uniform",
                                                   "max_frames": 8}}},
                {"type": "text", "text": NS05_QUESTION}]}],
        }
        st, _h, tr = self.http.post_sse(
            "/v1/chat/completions", body, timeout=self.args.timeout)
        self.check(ns, "video_understanding_http", st == 200, value=st)
        desc = tr.content.strip()
        self.check(ns, "multi_frame_description_nonempty", len(desc) >= 20,
                   value=desc[:200])
        self.check(ns, "video_understanding_no_error", tr.error is None,
                   detail=json.dumps(tr.error)[:200])

        # Co-creation follow-up: cyberpunk night + motion.
        body2 = {
            "model": self.args.model, "stream": True,
            "temperature": 0, "seed": 5, "max_tokens": 512,
            "session_id": "w123-2-ns05", "session_history": True,
            "modalities": ["text", "image", "video"],
            "narrative": {"enabled": True, "visual_mode": "auto",
                          "max_slots": 2, "allow_text_only": True,
                          "continuity_mode": "i2v_chain"},
            "image": {"size": "512x512", "output_format": "png"},
            "video": {"size": "512x288", "num_frames": 29, "fps": 16},
            "messages": [{"role": "user", "content": NS05_FOLLOWUP}],
        }
        st2, _h2, tr2 = self.http.post_sse(
            "/v1/chat/completions", body2, timeout=self.args.timeout)
        imgs = tr2.artifacts.of_kind("image")
        vids = tr2.artifacts.of_kind("video")
        self.ns_bucket(ns)["metrics"]["cocreate_slots"] = [
            {"index": u.get("slot_index"), "media": u.get("media_type"),
             "anchor": u.get("anchor_slot_index")}
            for _t, u in tr2.unified if u.get("kind") == "visual_slot"]
        self.check(ns, "cocreate_http", st2 == 200, value=st2)
        self.check(ns, "cocreate_png", len(imgs) >= 1 and bool(imgs[0]["data"]),
                   value=len(imgs))
        self.check(ns, "cocreate_i2v_mp4", len(vids) >= 1 and bool(vids[0]["data"]),
                   value=len(vids),
                   detail=json.dumps(self.ns_bucket(ns)["metrics"]["cocreate_slots"],
                                     ensure_ascii=False)[:300])
        if imgs and imgs[0]["data"]:
            p = self.save_artifact(ns, "cyberpunk", imgs[0]["data"], "png")
            dims = png_dimensions(imgs[0]["data"])
            self.check(ns, "cocreate_png_valid", dims is not None, value=dims)
        if vids and vids[0]["data"]:
            p = self.save_artifact(ns, "cyberpunk-motion", vids[0]["data"], "mp4")
            try:
                _i, v, _a = self.media.video_streams(p)
                self.check(ns, "cocreate_mp4_h264",
                           v and v.get("codec_name") == "h264",
                           value=(v or {}).get("codec_name"))
            except Exception as e:
                self.check(ns, "cocreate_mp4_h264", False, detail=repr(e))

    # -- NS-06 -------------------------------------------------------------
    def ns06(self):
        ns = "NS-06"
        # slot 0: keyframe T2I 1024^2
        r0 = {"kind": "image", "prompt": NS06_KEYFRAME_PROMPT,
              "size": "1024x1024", "steps": 12, "seed": 201}
        st0, _h, raw0 = self.http.render(r0, timeout=self.args.timeout)
        self.check(ns, "slot0_t2i_200", st0 == 200 and raw0[:8] == b"\x89PNG\r\n\x1a\n",
                   value=st0)
        p0 = self.save_artifact(ns, "slot0-keyframe", raw0, "png") if st0 == 200 else None

        # unconditioned T2I with the edit prompt (distinctness reference).
        rt = {"kind": "image", "prompt": NS06_EDIT_PROMPT,
              "size": "1024x1024", "steps": 12, "seed": 202}
        stt, _ht, rawt = self.http.render(rt, timeout=self.args.timeout)
        pt = self.save_artifact(ns, "uncond-t2i", rawt, "png") if stt == 200 else None
        self.check(ns, "uncond_t2i_200", stt == 200, value=stt)

        # slot 1: I2I edit conditioned on slot 0.
        r1 = {"kind": "image", "prompt": NS06_EDIT_PROMPT,
              "size": "1024x1024", "steps": 12, "seed": 203,
              "image": data_url(raw0, "image/png")}
        st1, _h1, raw1 = self.http.render(r1, timeout=self.args.timeout)
        self.check(ns, "slot1_i2i_edit_200",
                   st1 == 200 and raw1[:8] == b"\x89PNG\r\n\x1a\n", value=st1)
        p1 = self.save_artifact(ns, "slot1-edit", raw1, "png") if st1 == 200 else None

        if p0 and p1:
            rgb0 = self.media.raw_frame(p0, 512, 512)
            rgb1 = self.media.raw_frame(p1, 512, 512)
            l1_src = mean_abs_l1(rgb0, rgb1)
            self.check(ns, "edit_l1_vs_source_15",
                       l1_src >= GATE_EDIT_L1_VS_SOURCE,
                       value=round(l1_src, 2), threshold=GATE_EDIT_L1_VS_SOURCE)
            if pt:
                rgbt = self.media.raw_frame(pt, 512, 512)
                l1_t2i = mean_abs_l1(rgb1, rgbt)
                self.check(ns, "edit_distinct_from_uncond_t2i_10",
                           l1_t2i >= GATE_EDIT_L1_VS_T2I,
                           value=round(l1_t2i, 2), threshold=GATE_EDIT_L1_VS_T2I)

        # slot 2: I2V anchored on slot 1. Use the same 1:1 geometry as the
        # keyframe so the first-frame PSNR isolates anchoring from the
        # center-cover crop geometry (aspect-ratio coverage is NS-02).
        r2 = {"kind": "video", "prompt": NS06_MOTION_PROMPT,
              "size": "512x512", "steps": 20, "num_frames": 29, "fps": 16,
              "guidance_scale": 5.0, "seed": 204,
              "image": data_url(raw1 if st1 == 200 else raw0, "image/png")}
        st2, _h2, raw2 = self.http.render(r2, timeout=self.args.timeout)
        self.check(ns, "slot2_i2v_200", st2 == 200 and raw2[4:8] == b"ftyp",
                   value=st2)
        if st2 == 200:
            p2 = self.save_artifact(ns, "slot2-video", raw2, "mp4")
            self._verify_video_anchor(ns, "slot2_i2v", p2, p1 or p0,
                                      expect_audio=False)

    # -- NS-07 -------------------------------------------------------------
    def _zmq(self, port, obj):
        with ZmqReq("127.0.0.1", port, timeout=20) as z:
            return z.request(obj)

    def _compile_cubin(self, source_rel, out_name, includes=()):
        src = Path(self.args.src_root) / source_rel
        out = self.media_dir / out_name
        cmd = [self.args.nvcc, "--cubin", "-arch=sm_90a", "-O3"]
        for inc in includes:
            cmd += ["-I", str(Path(self.args.src_root) / inc)]
        cmd += [str(src), "-o", str(out)]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = "/usr/local/cuda/compat:" + env.get(
            "LD_LIBRARY_PATH", "")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                              env=env)
        if proc.returncode != 0:
            raise RuntimeError("nvcc %s failed: %s"
                               % (source_rel, proc.stderr[-1200:]))
        return out

    def ns07(self):
        ns = "NS-07"
        b = self.ns_bucket(ns)
        errors = []
        barrier = threading.Barrier(7)
        outcomes = {}

        def lane_text():
            barrier.wait()
            try:
                body = {"model": self.args.model, "stream": True,
                        "max_tokens": 64, "temperature": 0,
                        "messages": [{"role": "user",
                                      "content": "What is 2+2? Answer briefly."}]}
                st, _h, tr = self.http.post_sse(
                    "/v1/chat/completions", body, timeout=300)
                outcomes["text"] = (st == 200 and bool(tr.content))
            except Exception as e:
                outcomes["text"] = False
                errors.append("text:%r" % e)

        def lane_image():
            barrier.wait()
            try:
                st, _h, raw = self.http.render(
                    {"kind": "image", "prompt": "a red cube",
                     "size": "512x512", "steps": 4, "seed": 1}, timeout=300)
                outcomes["image"] = st == 200 and raw[:8] == b"\x89PNG\r\n\x1a\n"
            except Exception as e:
                outcomes["image"] = False
                errors.append("image:%r" % e)

        def lane_video():
            barrier.wait()
            try:
                st, _h, raw = self.http.render(
                    {"kind": "video", "prompt": "moving light",
                     "size": "320x192", "steps": 4, "num_frames": 9,
                     "fps": 16, "seed": 2}, timeout=400)
                outcomes["video"] = st == 200 and raw[4:8] == b"ftyp"
            except Exception as e:
                outcomes["video"] = False
                errors.append("video:%r" % e)

        def lane_tts():
            barrier.wait()
            try:
                st, _h, raw = self.http.post_json(
                    "/v1/audio/speech",
                    {"model": self.args.model, "input": "Concurrency lane.",
                     "voice": "vivian", "response_format": "wav"}, timeout=180)
                outcomes["tts"] = st == 200 and raw.startswith(b"RIFF")
            except Exception as e:
                outcomes["tts"] = False
                errors.append("tts:%r" % e)

        def lane_asr():
            barrier.wait()
            try:
                _w, pcm = self.tts_to_wav16("The quick brown fox.", "ns07-asr")
                boundary = "----w1232boundary"
                body = b"--" + boundary.encode() + b"\r\n"
                body += b'Content-Disposition: form-data; name="model"\r\n\r\n'
                body += self.args.model.encode() + b"\r\n"
                body += b"--" + boundary.encode() + b"\r\n"
                body += (b'Content-Disposition: form-data; name="file"; '
                         b'filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n')
                wav = self.media_dir / "ns07-asr-16k.wav"
                body += wav.read_bytes() + b"\r\n--" + boundary.encode() + b"--\r\n"
                st, _h, raw = self.http.request(
                    "POST", "/v1/audio/transcriptions", raw_body=body,
                    headers={"Content-Type":
                             "multipart/form-data; boundary=" + boundary})
                outcomes["asr"] = st == 200 and len(raw) > 10
            except Exception as e:
                outcomes["asr"] = False
                errors.append("asr:%r" % e)

        def lane_invalid():
            barrier.wait()
            try:
                st, _h, raw = self.http.post_json(
                    "/v1/chat/completions",
                    {"model": self.args.model, "messages": [],
                     "bogus_field": 1}, timeout=60)
                outcomes["invalid_400"] = st in (400, 422)
            except Exception as e:
                outcomes["invalid_400"] = False
                errors.append("invalid:%r" % e)

        def lane_abort():
            barrier.wait()
            rid = "w1232-ns07-abort-%d" % (int(time.time()) % 100000)
            try:
                def go():
                    self.http.render(
                        {"kind": "video", "prompt": "long detailed motion",
                         "size": "512x288", "steps": 24, "num_frames": 29,
                         "seed": 5, "request_id": rid}, timeout=200)
                t = threading.Thread(target=go, daemon=True)
                t.start()
                time.sleep(2.5)
                ast, _ah, _ar = self.http.post_json(
                    "/abort", {"request_id": rid}, timeout=15)
                self.wait_idle(20)
                outcomes["abort"] = ast == 200
            except Exception as e:
                outcomes["abort"] = False
                errors.append("abort:%r" % e)

        threads = [threading.Thread(target=fn, daemon=True)
                   for fn in (lane_text, lane_image, lane_video, lane_tts,
                              lane_asr, lane_invalid, lane_abort)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=600)
        self.wait_idle()
        for lane, ok in sorted(outcomes.items()):
            self.check(ns, "lane_%s" % lane, bool(ok), value=ok)
        self.check(ns, "concurrency_no_thread_errors", not errors,
                   detail="; ".join(errors[:5]))
        idle = self.wait_idle()
        self.check(ns, "in_flight_zero_after_mix", idle.get("in_flight") == 0,
                   value=idle.get("in_flight"))

        # ---- Live P3b cubin hot reload on inkling + h3 image + video ----
        reloads = [
            ("inkling_cubin", 43501,
             ("native/inkling2/inkling2_decode_hot.cu",
              "w1232-inkling.cubin", ())),
            ("h3_image_cubin", 43502,
             ("native/h3/h3_kernels_hot.cu", "w1232-h3img.cubin",
              ("native/h3",))),
            ("h3_video_cubin", 43503,
             ("native/h3_video/h3_video_kernels_hot.cu",
              "w1232-h3vid.cubin", ("native/h3_video", "native/h3"))),
        ]
        for label, port, (src, out, inc) in reloads:
            try:
                cubin = self._compile_cubin(src, out, inc)
                sha = sha256_hex(cubin.read_bytes())
                rep = self._zmq(port, {"op": "reload_cubin",
                                       "cubin_path": str(cubin),
                                       "expected_sha256": sha})
                committed = bool(rep.get("committed"))
                self.check(ns, "p3b_reload_%s" % label, committed,
                           value={k: rep.get(k) for k in
                                  ("committed", "load_ms", "sha256", "error")})
                rb = self._zmq(port, {"op": "rollback"})
                self.check(ns, "p3b_rollback_%s" % label,
                           bool(rb.get("committed", True)) or "error" not in rb,
                           value=rb.get("committed"))
            except Exception as e:
                self.check(ns, "p3b_reload_%s" % label, False, detail=repr(e))

        # ---- Live P3c .so hot reload on inkling ----
        try:
            so = self.media_dir / "w1232_logic_plugin.so"
            src = Path(self.args.src_root) / "native/inkling2/inkling2_logic_plugin.cpp"
            cmd = [self.args.cxx, "-std=c++20", "-shared", "-fPIC", "-O2",
                   "-I", str(Path(self.args.src_root) / "native/inkling2"),
                   "-DUMM_LOGIC_REV=1", "-DUMM_LOGIC_STRICT=0",
                   '-DUMM_LOGIC_TAG="w1232-live"', str(src), "-o", str(so)]
            env = dict(os.environ)
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=180, env=env)
            self.check(ns, "p3c_plugin_compile", proc.returncode == 0,
                       detail=proc.stderr[-500:])
            if proc.returncode == 0:
                sha = sha256_hex(so.read_bytes())
                rep = self._zmq(43501, {"op": "reload_logic_so",
                                         "so_path": str(so),
                                         "expected_sha256": sha})
                self.check(ns, "p3c_reload_so", bool(rep.get("committed")),
                           value={k: rep.get(k) for k in
                                  ("committed", "logic_generation",
                                   "logic_abi_tag", "error")})
                st = self._zmq(43501, {"op": "status"})
                lp = st.get("logic_plugin", {})
                self.check(ns, "p3c_status_active",
                           lp.get("state") not in ("", "builtin")
                           or bool(lp.get("path") and lp.get("path") != "builtin"),
                           value={"state": lp.get("state"),
                                  "path": lp.get("path")})
                rb = self._zmq(43501, {"op": "rollback_logic_so"})
                self.check(ns, "p3c_rollback", bool(rb.get("committed", True)),
                           value=rb.get("committed"))
        except Exception as e:
            self.check(ns, "p3c_reload_so", False, detail=repr(e))

        # Post-reload sanity: text + tiny image + tiny video.
        try:
            st, _h, tr = self.http.post_sse(
                "/v1/chat/completions",
                {"model": self.args.model, "stream": True, "max_tokens": 32,
                 "messages": [{"role": "user", "content": "Say ok."}]},
                timeout=180)
            self.check(ns, "post_reload_text_ok", st == 200 and bool(tr.content))
        except Exception as e:
            self.check(ns, "post_reload_text_ok", False, detail=repr(e))
        try:
            st, _h, raw = self.http.render(
                {"kind": "image", "prompt": "a blue square",
                 "size": "512x512", "steps": 4, "seed": 3}, timeout=300)
            self.check(ns, "post_reload_image_ok",
                       st == 200 and raw[:8] == b"\x89PNG\r\n\x1a\n", value=st)
        except Exception as e:
            self.check(ns, "post_reload_image_ok", False, detail=repr(e))
        try:
            st, _h, raw = self.http.render(
                {"kind": "video", "prompt": "brief motion",
                 "size": "320x192", "steps": 4, "num_frames": 9, "seed": 4},
                timeout=400)
            self.check(ns, "post_reload_video_ok",
                       st == 200 and raw[4:8] == b"ftyp", value=st)
        except Exception as e:
            self.check(ns, "post_reload_video_ok", False, detail=repr(e))

        self.wait_idle()
        gpu_after = self._gpu_snapshot()
        b["gpu_before"] = self._gpu_before
        b["gpu_after"] = gpu_after
        # Stable VRAM: no OWNED GPU grows by more than 4 GiB after reloads.
        # Only the mandated physical set (--gpus) is ours; other GPUs may host
        # concurrent tenants and must not gate this stack.
        allowed = {int(x) for x in str(self.args.gpus).split(",") if x.strip()}
        growth, excluded, stable = vram_growth(
            self._gpu_before, gpu_after, allowed)
        self.check(ns, "vram_stable_after_reload", stable,
                   value={"owned_growth_mib": growth,
                          "excluded_growth_mib": excluded})

    # -- NS-08 -------------------------------------------------------------
    def ns08(self):
        ns = "NS-08"
        st, _h, raw = self.http.get("/", timeout=30)
        head = raw[:4000].lower()
        self.check(ns, "root_serves_web_index",
                   st == 200 and b"<html" in raw.lower() and len(raw) > 2000,
                   value=st, detail="bytes=%d" % len(raw))
        st, _h, raw = self.http.get("/v1/models", timeout=30)
        try:
            models = json.loads(raw.decode())
            ids = [m.get("id") for m in models.get("data", [])]
        except Exception:
            ids = []
        self.check(ns, "models_returns_inkling2_native",
                   st == 200 and self.args.model in ids, value=ids)
        st, _h, raw = self.http.get("/ready", timeout=30)
        self.check(ns, "ready_200", st == 200
                   and json.loads(raw.decode()).get("status") == "ready",
                   value=st)
        # Zero fatal server/stage errors across the whole run.
        fatal = []
        patterns = ("terminate called", "Segmentation fault", "FATAL",
                    "panic:", "core dumped", "uncaught exception",
                    "CUDA error", "cudaError")
        for log in self.args.server_log:
            p = Path(log)
            if not p.exists():
                continue
            try:
                text = p.read_text(errors="replace")
            except Exception:
                continue
            for pat in patterns:
                if pat in text:
                    # Ignore CUDA error strings that only appear in benign
                    # context? Fail closed on real crash signatures.
                    fatal.append("%s:%s" % (p.name, pat))
        self.check(ns, "zero_fatal_log_signatures", not fatal,
                   value=sorted(set(fatal))[:8], required=True)

    # -- orchestration -----------------------------------------------------
    def run(self, only=None):
        order = ["NS-01", "NS-02", "NS-03", "NS-04", "NS-05",
                 "NS-06", "NS-07", "NS-08"]
        only = set(only or order)
        ns01_trace = None
        for ns in order:
            if ns not in only:
                continue
            print("\n=== %s ===" % ns, flush=True)
            t0 = time.perf_counter()
            try:
                if ns == "NS-01":
                    ns01_trace = self.ns01()
                elif ns == "NS-02":
                    self.ns02(ns01_trace)
                else:
                    getattr(self, ns.lower().replace("-", ""))()
            except Exception as e:
                import traceback
                self.check(ns, "ns_exception", False, detail=traceback.format_exc()[-1200:])
            self.ns_bucket(ns)["wall_ms"] = (time.perf_counter() - t0) * 1000
            self.wait_idle()
        return self.report()

    def report(self):
        gate = evaluate_gate(self.checks)
        wall = (time.perf_counter() - self.wall_start) * 1000
        report = {
            "suite": "flagship_ns_e2e_live",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "started_local": self.started,
            "wall_ms": round(wall, 1),
            "args": {k: v for k, v in vars(self.args).items()
                     if k not in ("api_key",)},
            "model": self.args.model,
            "checks": self.checks,
            "ns": self.ns_data,
            "gpu_before": self._gpu_before,
            "gpu_after": self._gpu_snapshot(),
            "gate": gate,
        }
        Path(self.args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(self.args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=2))
        return report


def build_parser():
    p = argparse.ArgumentParser(description="W123-2 flagship NS E2E live suite")
    p.add_argument("--base-url", default=os.environ.get(
        "UMM_BASE_URL", "http://127.0.0.1:43401"))
    p.add_argument("--realtime-url", default=os.environ.get(
        "UMM_REALTIME_URL", "ws://127.0.0.1:43402/v1/realtime"))
    p.add_argument("--model", default="inkling2-native")
    p.add_argument("--api-key", default=os.environ.get("UMMINFER_API_KEY"))
    p.add_argument("--out-dir", default="/tmp/w123-2/e2e")
    p.add_argument("--report", default="/tmp/w123-2/e2e-report.json")
    p.add_argument("--src-root", default="/tmp/w123-2/src")
    p.add_argument("--video-fixture", default="")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ffprobe", default="ffprobe")
    p.add_argument("--nvcc", default="nvcc")
    p.add_argument("--cxx", default="c++")
    p.add_argument("--gpus", default="2,3,4,5,6,7",
                   help="physical GPU indices owned by this run (VRAM gate scope)")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--ns", default="", help="comma list, e.g. NS-01,NS-04")
    p.add_argument("--server-log", action="append", default=[])
    p.add_argument("--stage-log-dir", default="/tmp/w123-2/logs")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.server_log:
        args.server_log = [str(Path(args.stage_log_dir) / "server.log")]
    # Stage logs scanned by NS-08.
    for name in ("asr", "tts", "inkling2", "h3-unified"):
        args.server_log.append(str(Path(args.stage_log_dir) / (name + ".log")))
    only = [x.strip() for x in args.ns.split(",") if x.strip()]
    suite = FlagshipSuite(args)
    report = suite.run(only=only or None)
    g = report["gate"]
    print("\n===== GATE %s (%d/%d required passed) ====="
          % ("PASS" if g["passed"] else "FAIL",
             g["required_passed"], g["required_total"]))
    for f in g["failures"]:
        print("  FAIL %s %s: %s" % (f["ns"], f["name"], f["detail"][:160]))
    print("report: %s" % args.report)
    return 0 if g["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
