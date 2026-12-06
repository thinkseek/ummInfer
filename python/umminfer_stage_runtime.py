#!/usr/bin/env python3
"""Shared microkernel for ummInfer external Python stages.

Every external stage (FLUX.2, Wan video, MiniMax-H3, Inkling-2, MLX-LM, tiny
ASR) speaks the same ZeroMQ + MessagePack protocol and repeats the same
transport, cancellation and reload bookkeeping. This module holds that shared
layer once:

* MessagePack framing and the standard ``stage_ready`` / ``complete`` /
  ``stream`` wire builders.
* :class:`AbortRegistry` — bounded abort tombstones, one live
  :class:`threading.Event` per in-flight request and outbox suppression.
* :class:`ExternalStageServer` — PULL entry, PUSH completion, SUB abort/control
  sockets, periodic readiness heartbeats, a single-worker (or bounded-pool)
  request loop and clean SIGINT/SIGTERM shutdown with no late output.
* Optional P2 hot-reload wiring through :mod:`umminfer_hot_reload`.
* Image/video validation and encoding helpers shared by the media stages.

Only the Python standard library is required to import this module. ``zmq``
and ``msgpack`` are optional until a stage actually starts a socket loop, so
text-only unit tests run without them.
"""

import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import json
from pathlib import Path
import queue
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

# Stages are also loaded by importlib from an explicit path under ``python -I``
# (no script directory on sys.path). Make sibling modules importable in every
# loading mode. Insert is idempotent once the directory is already present.
_PYTHON_DIR = str(Path(__file__).resolve().parent)
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

try:  # pragma: no cover - optional for pure-Python unit tests
    import msgpack
except ImportError:  # pragma: no cover
    msgpack = None

try:  # pragma: no cover - optional for pure-Python unit tests
    import zmq
except ImportError:  # pragma: no cover
    zmq = None

from umminfer_hot_reload import (
    ReloadableLogicUnit,
    StageReloadParticipant,
    StageStateHolder,
)


# An abort that arrives before its submit leaves a tombstone. The tombstone is
# removed when the submit is dispatched, when the request finishes, or by this
# deadline if no submit follows.
ABORT_TOMBSTONE_TTL_S = 60.0

# Periodic stage_ready re-registration. A restarted gateway rebuilds its ready
# set from these frames, so a server restart never requires a stage restart.
READY_HEARTBEAT_S = 1.0

# Mirror UnifiedEngine kMaxArtifactImageBytes / kMaxArtifactVideoBytes (48 MiB)
# so oversized encodings fail fast inside the stage with a clear message.
MAX_IMAGE_ARTIFACT_BYTES = 48 * 1024 * 1024
MAX_VIDEO_ARTIFACT_BYTES = 48 * 1024 * 1024

# Mirror the stage_common.cpp image input limit (48 MiB decoded bytes).
MAX_INPUT_IMAGE_BYTES = 48 * 1024 * 1024

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"

# A stage stops reading control frames once its internal queue holds this many
# submits; back-pressure stays inside ZMQ instead of growing without bound.
PENDING_QUEUE_LIMIT = 128


class RequestAborted(Exception):
    """Raised inside a backend when the stage receives a coordinator abort."""


# ---------------------------------------------------------------------------
# Wire framing
# ---------------------------------------------------------------------------


def pack_message(message):
    return msgpack.packb(message, use_bin_type=True)


def unpack_message(data):
    return msgpack.unpackb(data, raw=False, strict_map_key=False)


def build_stage_ready(name):
    return {"type": "stage_ready", "from_stage": name}


def build_complete(name, request_id, success, result=None, error=None):
    return {
        "type": "complete",
        "request_id": request_id,
        "from_stage": name,
        "success": bool(success),
        "result": {} if result is None else result,
        "error": error,
    }


def build_error_complete(name, request_id, error):
    return build_complete(name, request_id, False, result={}, error=str(error))


def build_stream_delta(name, request_id, chunk):
    return {"type": "stream", "request_id": request_id,
            "from_stage": name, "chunk": chunk}


# ---------------------------------------------------------------------------
# Shared validation and media helpers
# ---------------------------------------------------------------------------


def parse_size(size_str, default_width, default_height, align=16,
               min_dim=256, max_dim=2048):
    """Parse a WxH string and validate alignment and bounds."""
    if size_str is None:
        width, height = default_width, default_height
    else:
        if not isinstance(size_str, str) or "x" not in size_str.lower():
            raise ValueError("size must be formatted as WIDTHxHEIGHT")
        parts = size_str.lower().split("x")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            raise ValueError("size must contain positive integers WIDTHxHEIGHT")
        width, height = int(parts[0]), int(parts[1])
    if width < min_dim or height < min_dim or width > max_dim or height > max_dim:
        raise ValueError(
            f"size {width}x{height} is outside [{min_dim}, {max_dim}]")
    if align > 1 and (width % align != 0 or height % align != 0):
        raise ValueError(f"size {width}x{height} must be divisible by {align}")
    return width, height


def align_frame_count(seconds, fps, max_frames, temporal_stride=4):
    """Compute a valid Wan/DiT frame count (k * temporal_stride + 1)."""
    if seconds < 1:
        raise ValueError("seconds must be a positive integer")
    if fps < 1 or fps > 60:
        raise ValueError("fps must be between 1 and 60")
    raw = int(seconds) * int(fps)
    target = max(temporal_stride + 1, min(raw, max_frames))
    if temporal_stride > 1:
        steps = max(1, (target - 1) // temporal_stride)
        target = steps * temporal_stride + 1
        while target > max_frames and steps > 1:
            steps -= 1
            target = steps * temporal_stride + 1
    return target


def is_valid_png(data):
    """Structural check for a PNG signature and IHDR chunk."""
    return (isinstance(data, (bytes, bytearray)) and len(data) >= 33
            and bytes(data[:8]) == PNG_SIGNATURE and bytes(data[12:16]) == b"IHDR")


def is_valid_mp4_header(data):
    """Quick structural check for an ISO BMFF ftyp box before returning bytes."""
    return (isinstance(data, (bytes, bytearray)) and len(data) >= 12
            and data[4:8] == b"ftyp")


def is_png_or_jpeg(raw):
    return raw.startswith(PNG_SIGNATURE) or raw.startswith(JPEG_SIGNATURE)


def decode_data_url(value, max_bytes=MAX_INPUT_IMAGE_BYTES):
    """Decode a base64 ``data:`` URL into raw image bytes.

    Only inline data URLs are accepted; http(s) URLs and local paths are
    rejected so a stage never fetches caller-controlled locations.
    """
    if not isinstance(value, str) or not value.startswith("data:"):
        raise ValueError(
            "image must be a base64 data: URL; http(s) and local paths are rejected")
    comma = value.find(",")
    if comma < 0:
        raise ValueError("data URL has no payload separator")
    header = value[5:comma]
    if ";base64" not in header:
        raise ValueError("data URL must carry a base64 payload")
    payload = value[comma + 1:]
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError(f"data URL payload is not valid base64: {exc}") from exc
    if not raw:
        raise ValueError("data URL payload is empty")
    if len(raw) > max_bytes:
        raise ValueError(
            f"decoded image ({len(raw)} bytes) exceeds {max_bytes} byte limit")
    if not is_png_or_jpeg(raw):
        raise ValueError("decoded image is not PNG or JPEG")
    return raw


def decode_image_input(value, max_bytes=MAX_INPUT_IMAGE_BYTES):
    """Decode a data URL or validate exact internal binary image bytes."""
    if isinstance(value, str):
        return decode_data_url(value, max_bytes=max_bytes)
    if not isinstance(value, (bytes, bytearray)):
        raise ValueError("image must be a base64 data URL or MessagePack binary")
    raw = bytes(value)
    if not raw:
        raise ValueError("binary image payload is empty")
    if len(raw) > max_bytes:
        raise ValueError(
            f"decoded image ({len(raw)} bytes) exceeds {max_bytes} byte limit")
    if not is_png_or_jpeg(raw):
        raise ValueError("decoded image is not PNG or JPEG")
    return raw


def pil_open_rgb(raw, image_opener=None):
    """Open validated PNG/JPEG bytes as an RGB PIL image (PIL imported lazily)."""
    if image_opener is None:
        from PIL import Image
        image_opener = Image.open
    return image_opener(io.BytesIO(raw)).convert("RGB")


def encode_png(width, height, rgb, level=6):
    """Encode raw RGB bytes as a PNG without any third-party dependency."""
    stride = width * 3
    if len(rgb) != stride * height:
        raise ValueError(
            f"expected {stride * height} RGB bytes, got {len(rgb)}")

    def chunk(tag, payload):
        body = tag + payload
        return (struct.pack(">I", len(payload)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    raw = bytearray()
    for row in range(height):
        raw.append(0)  # filter type 0 (None)
        raw += rgb[row * stride:(row + 1) * stride]
    return (PNG_SIGNATURE
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), level))
            + chunk(b"IEND", b""))


def png_dimensions(data):
    """Read (width, height, bit_depth, color_type) from a PNG IHDR chunk."""
    if not is_valid_png(data):
        raise ValueError("not a PNG")
    width, height, depth, color = struct.unpack(">IIBB", bytes(data[16:26]))
    return width, height, depth, color


def detect_model_revision(model_path, explicit_revision=None):
    """Return explicit revision, git HEAD, HF snapshot SHA, or UNKNOWN."""
    if explicit_revision:
        return explicit_revision
    path = Path(model_path)
    if path.exists():
        # HF cache layout: .../snapshots/<40-hex-sha>
        if path.parent.name == "snapshots" and len(path.name) == 40:
            try:
                int(path.name, 16)
                return path.name
            except ValueError:
                pass
        git_dir = path / ".git"
        if git_dir.exists():
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(path), "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
                if out:
                    return out
            except Exception:
                pass
    return "UNKNOWN"


def encode_frames_mp4(frames, fps, abort_flag=None, ffmpeg_bin="ffmpeg"):
    """Encode a sequence of uint8 RGB frames into a faststart H.264 MP4."""
    import numpy as np

    if len(frames) == 0:
        raise ValueError("video pipeline produced zero frames")
    first = np.asarray(frames[0])
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError(f"expected RGB frames (H, W, 3), got shape {first.shape}")
    height, width = int(first.shape[0]), int(first.shape[1])

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out_path = Path(tmp.name)
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-f", "mp4", str(out_path),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE)
    try:
        for frame in frames:
            if abort_flag is not None and abort_flag.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                raise RequestAborted("aborted during MP4 encoding")
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            proc.stdin.write(arr.tobytes())
        proc.stdin.close()
        proc.stdin = None
        while proc.poll() is None:
            if abort_flag is not None and abort_flag.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                raise RequestAborted("aborted while finalizing MP4")
            time.sleep(0.02)
        stderr = proc.stderr.read().decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {stderr}")
        mp4_bytes = out_path.read_bytes()
        if not is_valid_mp4_header(mp4_bytes):
            raise RuntimeError("ffmpeg produced invalid MP4 output (missing ftyp box)")
        return mp4_bytes, width, height
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Abort registry
# ---------------------------------------------------------------------------


class AbortRegistry:
    """Dual-channel abort state for one stage process.

    * ``tombstones`` maps a request id to its expiry deadline. An abort that
      arrives before the submit is remembered until the submit is dispatched
      or the TTL passes. The TTL is the only growth bound, so cancellation
      never depends on unrelated traffic volume.
    * ``flags`` holds the live :class:`threading.Event` for each in-flight
      request; backend generation polls it cooperatively.
    * ``pending`` holds submit frames not yet handed to a worker.
    """

    def __init__(self, ttl_s=ABORT_TOMBSTONE_TTL_S):
        self.ttl_s = float(ttl_s)
        self.tombstones = {}
        self.flags = {}
        self.pending = deque()
        self.local = threading.local()

    def expire(self):
        now = time.monotonic()
        for request_id in [key for key, deadline in self.tombstones.items()
                           if deadline <= now]:
            del self.tombstones[request_id]

    def record(self, request_id):
        """Cancel a queued submit at once; tombstone a submit that arrives later.

        Returns True when a queued submit was removed.
        """
        self.expire()
        flag = self.flags.get(request_id)
        if flag is not None:
            flag.set()
        removed = any(message.get("request_id") == request_id
                      for message in self.pending)
        self.pending = deque(message for message in self.pending
                             if message.get("request_id") != request_id)
        self.tombstones[request_id] = time.monotonic() + self.ttl_s
        return removed

    def consume(self, request_id):
        """True when this request was aborted.

        Pool threads read their own flag; the control thread pops the
        tombstone so a pre-submit abort is consumed exactly once.
        """
        if getattr(self.local, "pool_thread", False):
            flag = getattr(self.local, "abort_flag", None)
            return flag is not None and flag.is_set()
        self.expire()
        return self.tombstones.pop(request_id, None) is not None

    def new_flag(self, request_id):
        flag = threading.Event()
        self.flags[request_id] = flag
        return flag

    def signal_all(self):
        for flag in list(self.flags.values()):
            flag.set()

    def finish(self, request_id):
        """Drop the per-request flag and any tombstone once the worker exits."""
        self.flags.pop(request_id, None)
        self.tombstones.pop(request_id, None)

    def is_suppressed(self, request_id):
        return request_id in self.tombstones


class _Finished:
    """Control-thread marker that a request thread left the pool."""

    __slots__ = ("request_id",)

    def __init__(self, request_id):
        self.request_id = request_id


# ---------------------------------------------------------------------------
# Perf sink
# ---------------------------------------------------------------------------


class PerfLog:
    """Lazily opened JSON-lines measurement sink. Never raises into a request."""

    def __init__(self, path, label):
        self.path = path
        self.label = label
        self.sink = None
        self.lock = threading.Lock()

    def write(self, record):
        if self.path is None:
            return
        try:
            with self.lock:
                if self.sink is None:
                    Path(self.path).parent.mkdir(parents=True, exist_ok=True)
                    self.sink = open(self.path, "a", encoding="utf-8")
                self.sink.write(json.dumps(record, sort_keys=True) + "\n")
                self.sink.flush()
        except OSError as exc:
            print(f"{self.label} perf log write failed: {exc}", file=sys.stderr)

    def close(self):
        sink = self.sink
        self.sink = None
        if sink is not None:
            sink.close()


# ---------------------------------------------------------------------------
# Stage loop configuration and server
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StageLoopConfig:
    """Static loop parameters for one external stage process."""

    name: str
    recv_endpoint: str
    coordinator_endpoint: str
    abort_endpoint: str
    concurrency: int = 1
    heartbeat_s: float = READY_HEARTBEAT_S
    perf_log: str | None = None
    send_timeout_ms: int = 5000


class ExternalStageServer:
    """Persistent external-stage transport speaking ummInfer ZMQ/msgpack.

    One control thread owns every socket. Worker threads only run the
    stage-specific ``process`` and hand outgoing frames to an outbox queue,
    so ZeroMQ is never touched off the control thread.

    Class switches preserve each historical stage's exact wire behavior:

    * ``_PROCESS_TAKES_FLAG`` — media stages define ``process(message, flag)``;
      text stages define ``process(message)`` and read the flag themselves.
    * ``heartbeat_s=None`` — no periodic heartbeat and a blocking initial
      ``stage_ready`` (the MLX stage's historical behavior).
    * ``_SUPPRESS_LATE_OUTPUT`` — drop queued frames after abort/shutdown.
    """

    _PROCESS_TAKES_FLAG = True
    _BLOCKING_INITIAL_READY = False
    _ABORT_PERF_INFLIGHT = True
    _ENQUEUE_PERF = False
    _SHUTDOWN_SIGNALS_FLAGS = True
    _THREAD_PREFIX = "worker"

    def __init__(self, name, recv_endpoint, coordinator_endpoint, abort_endpoint,
                 *, backend=None, concurrency=1, heartbeat_s=READY_HEARTBEAT_S,
                 perf_log=None, send_timeout_ms=5000):
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) \
                or concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        self.name = name
        self.recv_endpoint = recv_endpoint
        self.coordinator_endpoint = coordinator_endpoint
        self.abort_endpoint = abort_endpoint
        self.backend = backend
        self.concurrency = int(concurrency)
        self.heartbeat_s = (None if heartbeat_s is None
                            else float(heartbeat_s))
        self.perf_log = perf_log
        self.send_timeout_ms = int(send_timeout_ms)

        self.aborts = AbortRegistry()
        # Public aliases: existing stages and tests read these maps directly.
        self.aborted = self.aborts.tombstones
        self.abort_flags = self.aborts.flags
        self.pending = self.aborts.pending
        self.local = self.aborts.local

        self.outbox = queue.Queue()
        self.inflight = set()
        self.running = True

        self.context = None
        self.recv_socket = None
        self.coordinator_socket = None
        self.abort_socket = None
        self.poller = None
        self._perf = PerfLog(perf_log, self._perf_label())

        # Optional P2 hot-reload wiring; enabled via enable_reload().
        self.state_holder = None
        self.reload_logic = None
        self.reload_participant = None

    # -- configuration hooks ----------------------------------------------

    @classmethod
    def from_config(cls, config: StageLoopConfig, **kwargs):
        return cls(
            config.name, config.recv_endpoint, config.coordinator_endpoint,
            config.abort_endpoint, concurrency=config.concurrency,
            heartbeat_s=config.heartbeat_s, perf_log=config.perf_log,
            send_timeout_ms=config.send_timeout_ms, **kwargs)

    def _perf_label(self):
        return f"{self.name} stage"

    def _model_label(self):
        backend = self.backend
        if backend is None:
            return "UNKNOWN"
        return getattr(backend, "model_id", None) or getattr(
            backend, "model", None) or "UNKNOWN"

    def _ready_line(self):
        return (f"ready name={self.name} model={self._model_label()} "
                f"revision={getattr(self.backend, 'revision', 'UNKNOWN')}")

    # -- perf --------------------------------------------------------------

    def write_perf(self, record):
        self._perf.write(record)

    # -- lifecycle ---------------------------------------------------------

    def load_resources(self):
        """Load the resident backend and record a standard load perf event.

        Stages with extra load fields (e.g. the Inkling backend name) or no
        backend object override this.
        """
        started = time.perf_counter()
        self.backend.load()
        self.write_perf({
            "event": "load",
            "stage": self.name,
            "model": self._model_label(),
            "revision": getattr(self.backend, "revision", "UNKNOWN"),
            "seconds": round(time.perf_counter() - started, 3),
        })

    def _close_backend(self):
        """Release backend-owned resources after sockets are down.

        A media backend without a close() method is a no-op. Failures are
        logged so cleanup never masks the shutdown path.
        """
        close_backend = getattr(self.backend, "close", None)
        if not callable(close_backend):
            return
        try:
            close_backend()
        except Exception as exc:
            print(f"{self.name} backend close failed: {exc}", file=sys.stderr)

    def start(self):
        self.load_resources()
        if not self.running:
            return
        if zmq is None:
            raise RuntimeError("pyzmq is required to run an external stage")
        self.context = zmq.Context()
        self.recv_socket = self.context.socket(zmq.PULL)
        self.recv_socket.RCVHWM = PENDING_QUEUE_LIMIT
        self.recv_socket.LINGER = 0
        self.recv_socket.bind(self.recv_endpoint)
        self.coordinator_socket = self.context.socket(zmq.PUSH)
        self.coordinator_socket.SNDHWM = PENDING_QUEUE_LIMIT
        self.coordinator_socket.SNDTIMEO = self.send_timeout_ms
        self.coordinator_socket.LINGER = 0
        self.coordinator_socket.connect(self.coordinator_endpoint)
        self.abort_socket = self.context.socket(zmq.SUB)
        self.abort_socket.RCVHWM = PENDING_QUEUE_LIMIT
        self.abort_socket.LINGER = 0
        self.abort_socket.connect(self.abort_endpoint)
        self.abort_socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.poller = zmq.Poller()
        self.poller.register(self.recv_socket, zmq.POLLIN)
        self.poller.register(self.abort_socket, zmq.POLLIN)
        if self._BLOCKING_INITIAL_READY:
            self.emit(build_stage_ready(self.name))
        else:
            self.announce_ready()
        print(self._ready_line(), flush=True)

    def close(self):
        self.running = False
        if self._SHUTDOWN_SIGNALS_FLAGS:
            self.aborts.signal_all()
        self._perf.close()
        sockets = (self.recv_socket, self.coordinator_socket, self.abort_socket)
        self.recv_socket = self.coordinator_socket = self.abort_socket = None
        context = self.context
        self.context = None
        for sock in sockets:
            if sock is not None:
                sock.close(linger=0)
        if context is not None:
            context.term()
        self._close_backend()

    def install_signal_handlers(self):
        def stop(signum, frame):
            self.running = False
            if self._SHUTDOWN_SIGNALS_FLAGS:
                self.aborts.signal_all()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

    def serve(self):
        """Standard process entrypoint: signal handlers, start, run, close."""
        self.install_signal_handlers()
        try:
            self.start()
            self.run()
        finally:
            self.close()

    # -- hot reload --------------------------------------------------------

    def enable_reload(self, logic_unit: ReloadableLogicUnit,
                      state_holder: StageStateHolder):
        """Attach a P2 reload participant; control_reload then works uniformly."""
        self.reload_logic = logic_unit
        self.state_holder = state_holder
        self.reload_participant = StageReloadParticipant(
            name=self.name, logic_unit=logic_unit, state_holder=state_holder,
            drain_tick=self._pump_abort_frames)

    def handle_control_reload(self, msg):
        """Process one control_reload frame and emit its ack to the coordinator."""
        ack = self.reload_participant.handle_control_reload(msg)
        if self.coordinator_socket is not None:
            try:
                self.coordinator_socket.send(pack_message(ack))
            except Exception as exc:
                print(f"{self.name} control_reload ack send failed: {exc}",
                      file=sys.stderr)
        return ack

    # -- sending -----------------------------------------------------------

    def emit(self, message):
        if getattr(self.local, "pool_thread", False):
            # Only the control thread owns the coordinator socket.
            self.outbox.put(message)
            return
        self.coordinator_socket.send(pack_message(message))

    def announce_ready(self):
        """Re-register without blocking the loop; the heartbeat retries.

        A dead or restarting gateway fills the PUSH queue; NOBLOCK drops this
        frame and the next heartbeat retries.
        """
        if self.coordinator_socket is None or zmq is None:
            return
        try:
            self.coordinator_socket.send(
                pack_message(build_stage_ready(self.name)), zmq.NOBLOCK)
        except zmq.Again:
            pass

    def emit_error(self, request_id, error):
        self.emit(build_error_complete(self.name, request_id, error))

    def complete_error(self, request_id, error):
        return build_error_complete(self.name, request_id, error)

    def emit_delta(self, request_id, chunk):
        self.emit(build_stream_delta(self.name, request_id, chunk))

    def receive(self, socket):
        return unpack_message(socket.recv())

    # -- abort handling ----------------------------------------------------

    def _pump_abort_frames(self):
        """Drain every queued abort SUB frame without blocking.

        Shared by the poll loop and the PREPARE reload drain tick, so abort
        delivery stays live while the control thread waits on a request.
        """
        if self.abort_socket is None or zmq is None:
            return
        while True:
            try:
                message = unpack_message(self.abort_socket.recv(zmq.NOBLOCK))
            except zmq.Again:
                return
            except Exception as exc:
                print(f"{self.name} discarded malformed abort: {exc}",
                      file=sys.stderr)
                return
            try:
                request_id = message["request_id"]
                if message.get("type") != "abort" \
                        or not isinstance(request_id, str):
                    raise ValueError("invalid abort message")
                self.record_abort(request_id)
            except Exception as exc:
                print(f"{self.name} discarded malformed abort: {exc}",
                      file=sys.stderr)

    def expire_aborts(self):
        self.aborts.expire()

    def record_abort(self, request_id):
        removed = self.aborts.record(request_id)
        record = {"event": "abort", "request_id": request_id,
                  "removed_pending": removed}
        if self._ABORT_PERF_INFLIGHT:
            record["in_flight"] = request_id in self.abort_flags
        self.write_perf(record)

    def consume_abort(self, request_id):
        return self.aborts.consume(request_id)

    # -- control loop ------------------------------------------------------

    def poll_events(self, timeout_ms=0):
        if getattr(self.local, "pool_thread", False):
            return
        if self.poller is None:
            return
        for index in range(64):
            events = dict(self.poller.poll(timeout_ms if index == 0 else 0))
            if not events:
                return
            if self.abort_socket in events:
                self._pump_abort_frames()
            if self.recv_socket not in events:
                continue
            if len(self.pending) >= PENDING_QUEUE_LIMIT:
                return
            try:
                message = unpack_message(self.recv_socket.recv())
                if not isinstance(message, dict):
                    raise ValueError("control message must be a map")
                message_type = message.get("type")
                if message_type == "shutdown":
                    self.running = False
                    if self._SHUTDOWN_SIGNALS_FLAGS:
                        self.aborts.signal_all()
                elif message_type == "abort":
                    request_id = message.get("request_id")
                    if not isinstance(request_id, str):
                        raise ValueError("invalid abort message")
                    self.record_abort(request_id)
                elif message_type == "submit":
                    self.pending.append(message)
                    self._on_submit_queued(message)
                elif message_type == "control_reload":
                    if self.reload_participant is None:
                        print(f"{self.name} ignored message type "
                              f"{message_type!r}", file=sys.stderr)
                    else:
                        self.handle_control_reload(message)
                else:
                    print(f"{self.name} ignored message type "
                          f"{message_type!r}", file=sys.stderr)
            except Exception as exc:
                print(f"{self.name} discarded malformed control message: {exc}",
                      file=sys.stderr)

    def _on_submit_queued(self, message):
        if self._ENQUEUE_PERF and self.perf_log is not None:
            request_id = message.get("request_id")
            if isinstance(request_id, str) and request_id:
                self.write_perf({"event": "queue_enqueue",
                                 "request_id": request_id})

    def dispatch(self, pool):
        while self.pending and len(self.inflight) < self.concurrency:
            message = self.pending.popleft()
            request_id = message.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                print(f"{self.name} discarded submit without a request id",
                      file=sys.stderr)
                continue
            if self.consume_abort(request_id):
                continue
            flag = self.aborts.new_flag(request_id)
            self.inflight.add(request_id)
            pool.submit(self._run_worker, message, flag)

    def _process(self, message, abort_flag):
        if self._PROCESS_TAKES_FLAG:
            self.process(message, abort_flag)
        else:
            self.process(message)

    def _run_worker(self, message, flag):
        self.local.pool_thread = True
        self.local.abort_flag = flag
        request_id = message.get("request_id")
        try:
            if self.reload_participant is not None:
                # The drain barrier covers the whole request; a PREPARE waits
                # for this guard to leave before the commit swap.
                with self.reload_participant.inference_guard():
                    self._process(message, flag)
            else:
                self._process(message, flag)
        finally:
            self.local.pool_thread = False
            self.local.abort_flag = None
            self.outbox.put(_Finished(request_id))

    def _should_suppress_outbox(self, item):
        """Policy for dropping a queued frame. Base sends every frame.

        Stages with strict late-output suppression (Inkling, H3) override it.
        """
        return False

    def drain_outbox(self):
        while True:
            try:
                item = self.outbox.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, _Finished):
                self.inflight.discard(item.request_id)
                self.aborts.finish(item.request_id)
                continue
            if self._should_suppress_outbox(item):
                continue
            self.emit(item)

    def run(self):
        pool = ThreadPoolExecutor(
            max_workers=self.concurrency,
            thread_name_prefix=f"{self.name}-{self._THREAD_PREFIX}")
        next_ready = (None if self.heartbeat_s is None
                      else time.monotonic() + self.heartbeat_s)
        try:
            while self.running:
                self.poll_events(5 if self.inflight else 100)
                self.dispatch(pool)
                self.drain_outbox()
                if next_ready is not None:
                    now = time.monotonic()
                    if now >= next_ready:
                        next_ready = now + self.heartbeat_s
                        self.announce_ready()
        finally:
            self.running = False
            if self._SHUTDOWN_SIGNALS_FLAGS:
                self.aborts.signal_all()
            pool.shutdown(wait=True)
            self.drain_outbox()
            self.close()
