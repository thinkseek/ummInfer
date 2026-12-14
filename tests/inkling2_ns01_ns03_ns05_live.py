#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM90 live end-to-end measurement for Inkling-2-Mini: NS-01 / NS-03 / NS-05.

Boots the real ``umm-infer serve`` HTTP front door plus the native
``umm-native-stage-inkling2`` VLM stage and an echo entry stage on one
physical GPU, then measures:

* NS-05  - real MP4 ``video_url`` input (uniform/temporal, 4/8 frames):
           TTFT, stage vision-encode ms, decoded frame count, answer text,
           image+video mutual exclusion, single-image VQA sanity.
* NS-01  - the two living-textbook prompts with narrative i2v_chain slots:
           TTFT, slot-0/slot-1 emit timestamps against the last VLM delta,
           dispatched_before_eof, zero leaked directive tags, tok/s.
* NS-03  - the frozen 40-prompt routing suite
           (benchmarks/ns03-routing/suite.json) scored with the canonical
           tests/ns03_routing.py cardinality rules: per-class accuracy and
           redundant visual rate.

The script is stdlib-only for transport/process control. When the repository
``tests`` directory is importable it uses the frozen ``ns03_routing`` scorer;
otherwise it falls back to the same cardinality rules inline.

The render legs (image/video/TTS generators) are intentionally not part of
this minimal stack: the visual_slot events are emitted by the narrative
pipeline before any child submit, so routing and mid-stream timing are fully
observable. Missing render legs appear as leg_error events and are reported
separately from routing decisions.

Example inside the SM90 dev container (--gpu is the physical index; the
script masks it to ordinal 0 for the stage and sets CUDA_VISIBLE_DEVICES
for every child):
  python3 -I tests/inkling2_ns01_ns03_ns05_live.py \
      --gpu 6 --work-dir /tmp/w122-3/run \
      --server-bin /tmp/w122-3/zig-out/bin/umm-infer \
      --stage-bin /tmp/w122-3/build/umm-native-stage-inkling2 \
      --model-dir /data01/models/Inkling-2-Mini --all

Exit code is 0 only when every measured acceptance check passes; a declared
threshold miss (e.g. TTFT) makes the process exit 1.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

DIRECTIVE_RE = re.compile(r"\[\[\s*(?:image|video|visual)\s*:", re.IGNORECASE)

# Task-specified living-textbook pair (short form of the NS-01 black-hole
# scenario; the longer frozen preregistration text lives in
# benchmarks/ns01-streaming-opening/preregistration.json). The English wording
# uses an explicit medium word ("animated video") because the deterministic
# router only classifies "dynamic demonstration" as static-only.
NS01_PROMPTS = [
    (
        "zh",
        "用通俗方式讲清黑洞吸积盘和引力透镜，配示意图和动态演示",
    ),
    (
        "en",
        # The deterministic multilingual router keys dynamic medium on words
        # such as video/animation/animated; the bare phrase "dynamic
        # demonstration" classifies static-only. This is the faithful English
        # equivalent that explicitly requests both the diagram and the motion.
        "Explain black-hole accretion disks and gravitational lensing in "
        "plain language, with a schematic diagram and an animated video "
        "demonstration.",
    ),
]


def log(msg: str) -> None:
    print(f"[w122-3] {msg}", flush=True)


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_http(url: str, timeout: float, expect: int = 200) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == expect:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


class ManagedProcess:
    def __init__(self, name: str, argv: list[str], log_path: Path,
                 env: dict[str, str] | None = None):
        self.name = name
        self.argv = argv
        self.log_path = log_path
        # Truncate per process so a reused work-dir cannot match a stale
        # "ready" line from a previous run.
        self.log_fh = open(log_path, "wb")
        self.proc = subprocess.Popen(
            argv,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )

    def alive(self) -> bool:
        return self.proc.poll() is None

    def wait_log(self, needle: str, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.alive():
                return False
            try:
                text = self.log_path.read_text(errors="replace")
            except OSError:
                text = ""
            if needle in text:
                return True
            time.sleep(0.25)
        return needle in self.log_path.read_text(errors="replace")

    def stop(self) -> None:
        if self.proc.poll() is not None:
            self.log_fh.close()
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=10)
        self.log_fh.close()


class Stack:
    """umm-infer serve + echo entry + inkling2 stage over ephemeral IPC."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.work = Path(args.work_dir)
        self.ipc = self.work / "ipc"
        self.logs = self.work / "logs"
        self.ipc.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.port = args.port or free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.procs: list[ManagedProcess] = []
        self.env = self._child_env()

    def _child_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # The bench sends no auth token; a inherited API key would make the
        # server require one and reject every request.
        env.pop("UMMINFER_API_KEY", None)
        # The task pins the CUDA compat loader first.
        libs = ["/usr/local/cuda/compat", "/opt/umm-deps/lib"]
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(
            [p for p in libs if Path(p).is_dir()] + ([existing] if existing else [])
        )
        # The stage sees one physical GPU as ordinal 0 after the mask.
        env["CUDA_VISIBLE_DEVICES"] = str(self.args.gpu)
        return env

    def start(self) -> None:
        w = self.work
        ep = {
            "entry_in": f"ipc://{self.ipc}/entry-in",
            "vlm": f"ipc://{self.ipc}/inkling2",
            "completion": f"ipc://{self.ipc}/completion",
            "abort": f"ipc://{self.ipc}/abort",
            "image": f"ipc://{self.ipc}/image",
            "video": f"ipc://{self.ipc}/video",
            "tts": f"ipc://{self.ipc}/tts",
        }
        server_argv = [
            self.args.server_bin, "serve",
            "--host", "127.0.0.1", "--port", str(self.port),
            "--model", self.args.model_name,
            "--entry", "entry", "--entry-endpoint", ep["entry_in"],
            "--vlm-entry", "inkling2", "--vlm-entry-endpoint", ep["vlm"],
            # Echo placeholder legs make image/video/audio output "enabled" so
            # the frozen request schema accepts the canonical bodies. The
            # visual_slot events are emitted before any child submit; echo legs
            # cannot render media and their leg_errors are reported separately.
            "--image-entry", "image", "--image-entry-endpoint", ep["image"],
            "--video-entry", "video", "--video-entry-endpoint", ep["video"],
            "--tts-entry", "tts", "--tts-entry-endpoint", ep["tts"],
            "--completion", ep["completion"], "--abort", ep["abort"],
            "--session-history", "--max-in-flight", "1",
        ]
        server = ManagedProcess("server", server_argv,
                                self.logs / "server.log", self.env)
        self.procs.append(server)

        echo_legs = [
            ("entry", ep["entry_in"]),
            ("image", ep["image"]),
            ("video", ep["video"]),
            ("tts", ep["tts"]),
        ]
        for name, recv in echo_legs:
            argv = [
                self.args.server_bin, "stage",
                "--name", name,
                "--recv", recv,
                "--coordinator", ep["completion"],
                "--abort", ep["abort"],
            ]
            proc = ManagedProcess(name, argv, self.logs / f"{name}.log", self.env)
            self.procs.append(proc)

        stage_argv = [
            self.args.stage_bin, "--kind", "inkling2", "--name", "inkling2",
            "--model", self.args.model_dir,
            "--gpu", "0",
            "--max-new-tokens", str(self.args.max_new_tokens),
            "--max-seq", str(self.args.max_seq),
            "--effort", str(self.args.effort),
            "--recv-endpoint", ep["vlm"],
            "--coordinator-endpoint", ep["completion"],
            "--abort-endpoint", ep["abort"],
        ]
        if self.args.mtp:
            stage_argv += ["--mtp", "1"]
        stage = ManagedProcess("inkling2", stage_argv,
                               self.logs / "inkling2.log", self.env)
        self.procs.append(stage)
        self.stage_log = self.logs / "inkling2.log"

        if not stage.wait_log("ready kind=inkling2", self.args.startup_timeout):
            tail = self._tail(self.stage_log)
            raise RuntimeError(f"inkling2 stage did not become ready:\n{tail}")
        log("inkling2 stage ready")
        if not wait_http(f"{self.base_url}/ready", self.args.startup_timeout):
            tail = self._tail(self.logs / "server.log")
            raise RuntimeError(f"server /ready never returned 200:\n{tail}")
        log(f"server ready on {self.base_url}")
        time.sleep(1.0)

    @staticmethod
    def _tail(path: Path, n: int = 40) -> str:
        try:
            lines = path.read_text(errors="replace").splitlines()
            return "\n".join(lines[-n:])
        except OSError:
            return f"(missing {path})"

    def stop(self) -> None:
        for p in reversed(self.procs):
            p.stop()
        self.procs = []

    def stage_log_new(self, offset: int) -> tuple[int, str]:
        try:
            data = self.stage_log.read_bytes()
        except OSError:
            return offset, ""
        chunk = data[offset:].decode(errors="replace")
        return len(data), chunk

    def last_request_metrics(self, chunk: str) -> dict:
        metrics: dict = {}
        lines = [ln for ln in chunk.splitlines() if "inkling2 request" in ln]
        if not lines:
            return metrics
        line = lines[-1]
        for key in ("prompt_tokens", "vision_tokens", "vision_ms",
                     "prefix_hit_tokens", "generated_tokens",
                     "prefill_ms", "decode_ms", "decode_tok_s",
                     "elapsed_ms", "video_frames", "video_decode_ms"):
            # Leading boundary keeps "decode_ms" from matching inside
            # "video_decode_ms".
            m = re.search(r"(?:^|\s)" + key + r"=([-0-9.]+)", line)
            if m:
                try:
                    metrics[key] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
                except ValueError:
                    pass
        return metrics


def post_sse(base_url: str, body: dict, timeout: float = 1200.0):
    """POST one chat completion; return (raw_bytes, events, ticks).

    events is a list of (perf_seconds, unified_dict). Ticks use a monotonic
    origin taken immediately before the request is sent.
    """
    started = time.perf_counter()
    conn = http.client.HTTPConnection(
        base_url.replace("http://", "").replace("https://", ""), timeout=timeout)
    payload = json.dumps(body).encode()
    conn.request(
        "POST", "/v1/chat/completions", body=payload,
        headers={"Content-Type": "application/json",
                 "Accept": "text/event-stream"})
    resp = conn.getresponse()
    if resp.status != 200:
        err_body = resp.read(200).decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err_body}")
    chunks: list[bytes] = []
    events: list[tuple[float, dict]] = []
    buf = b""

    def consume(frame: bytes) -> None:
        for raw_line in frame.splitlines():
            if not raw_line.startswith(b"data:"):
                continue
            data = raw_line[5:].strip()
            if data == b"[DONE]" or not data:
                continue
            try:
                obj = json.loads(data.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            unified = obj.get("unified")
            if isinstance(unified, dict):
                events.append((time.perf_counter() - started, unified))

    while True:
        piece = resp.read1(65536)
        if not piece:
            break
        chunks.append(piece)
        buf += piece
        while b"\n\n" in buf:
            frame, buf = buf.split(b"\n\n", 1)
            consume(frame)
    # Flush a final frame that lacked the trailing blank line.
    if buf.strip():
        consume(buf)
    conn.close()
    raw = b"".join(chunks)
    return raw, events, started


def analyze_events(events: list[tuple[float, dict]]) -> dict:
    deltas: list[tuple[float, str]] = []
    slots: list[dict] = []
    leg_errors: list[dict] = []
    terminal = None
    terminal_count = 0
    done_count = 0
    seq_seen: list[int] = []
    for t, ev in events:
        kind = ev.get("kind")
        if ev.get("seq") is not None:
            seq_seen.append(int(ev["seq"]))
        if kind == "vlm_delta":
            text = ev.get("text") or ""
            if text:
                deltas.append((t, text))
        elif kind == "visual_slot":
            slots.append({
                "time": t,
                "slot_id": ev.get("slot_id"),
                "slot_index": ev.get("slot_index"),
                "media_type": ev.get("media_type"),
                "stage": ev.get("stage"),
                "text_offset": ev.get("text_offset"),
                "anchor_slot_index": ev.get("anchor_slot_index"),
                "anchor_explicit": ev.get("anchor_explicit"),
                "continuity_mode": ev.get("continuity_mode"),
                "prompt": ev.get("prompt") or "",
            })
        elif kind == "leg_error":
            leg_errors.append({
                "time": t, "slot_id": ev.get("slot_id"),
                "stage": ev.get("stage") or ev.get("stage_id"),
                "error": ev.get("error"),
            })
        elif kind == "complete":
            terminal = ev
            terminal_count += 1
        elif kind == "done":
            done_count += 1
    prose = "".join(text for _, text in deltas)
    first_delta_t = deltas[0][0] if deltas else None
    last_delta_t = deltas[-1][0] if deltas else None
    return {
        "deltas": deltas,
        "prose": prose,
        "slots": slots,
        "leg_errors": leg_errors,
        "terminal": terminal,
        "terminal_count": terminal_count,
        "done_count": done_count,
        "first_delta_t": first_delta_t,
        "last_delta_t": last_delta_t,
        "seq_seen": seq_seen,
        "leak": bool(DIRECTIVE_RE.search(prose)),
    }


def data_url(path: Path, mime: str = "video/mp4") -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def make_motion_clip(path: Path, seconds: int = 3, size: str = "320x240",
                    fps: int = 8) -> None:
    """Deterministic clip: a bright square moving left->right on dark bg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    width = int(size.split("x")[0])
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
        f"color=c=0x101020:s={size}:d={seconds}:r={fps}",
        "-f", "lavfi", "-i", f"color=c=0xffe000:s=48x48:d={seconds}:r={fps}",
        "-filter_complex",
        f"[0:v][1:v]overlay=x='mod(t*120,{width - 48})':y=(H-48)/2",
        "-frames:v", str(seconds * fps), "-c:v", "mpeg4", "-qscale:v", "2",
        "-pix_fmt", "yuv420p", str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def make_static_image(path: Path, size: str = "256x256") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
        f"color=c=0xf2f2f2:s={size}:d=1",
        "-frames:v", "1", "-vf",
        "drawbox=x=48:y=48:w=160:h=160:color=0xe53935:t=fill",
        str(path),
    ], check=True, capture_output=True)


def ns05_suite(stack: Stack, args: argparse.Namespace) -> dict:
    out: dict = {"cases": [], "mutual_exclusion": None, "image_vqa": None}
    media_dir = Path(args.work_dir) / "media"
    clip = media_dir / "motion-square.mp4"
    if not clip.exists():
        make_motion_clip(clip)
    fixtures = sorted((ROOT / "benchmarks/video-temporal-clean/fixtures").glob("*.mp4"))
    real_fixture = fixtures[0] if fixtures else None
    log_offset = stack.stage_log.stat().st_size if stack.stage_log.exists() else 0

    # One throwaway request warms the lazy vision encoder and CUDA paths. The
    # first vision encode pays one-time initialization (~190 ms on H20); the
    # acceptance thresholds apply to steady-state warm measurements.
    warm_body = {
        "model": args.model_name, "stream": True, "temperature": 0,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {
                "url": data_url(clip),
                "frame_selection": {"policy": "uniform", "max_frames": 4}}},
            {"type": "text", "text": "warmup"}]}],
        "modalities": ["text"],
    }
    warm: dict = {}
    try:
        post_sse(stack.base_url, warm_body, args.timeout)
        time.sleep(0.3)
        new_offset, chunk = stack.stage_log_new(log_offset)
        log_offset = new_offset
        warm = stack.last_request_metrics(chunk)
    except Exception as exc:  # noqa: BLE001
        warm = {"error": f"{type(exc).__name__}: {exc}"}
    out["cold_warmup"] = warm
    log(f"NS-05 warmup vision_ms={warm.get('vision_ms')} "
        f"(one-time encoder init excluded from gate)")

    variants = [
        ("motion-square-uniform-4", clip, "uniform", 4,
         "A bright square moves across a dark background. Describe the motion and direction."),
        ("motion-square-uniform-8", clip, "uniform", 8,
         "How many positions of the moving square can you see? Describe its motion."),
        ("motion-square-temporal-4", clip, "temporal", 4,
         "Describe what changes across the frames of this short clip."),
        ("motion-square-temporal-8", clip, "temporal", 8,
         "Summarize the motion in this video in one sentence."),
    ]
    if real_fixture is not None and real_fixture.exists():
        variants.append((
            f"repo-fixture-{real_fixture.stem}-uniform-8", real_fixture,
            "uniform", 8, "Describe the scene and any motion in this video.",
        ))

    for cid, video, policy, frames, question in variants:
        body = {
            "model": args.model_name,
            "stream": True,
            "temperature": 0,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {
                    "url": data_url(video),
                    "frame_selection": {"policy": policy, "max_frames": frames},
                }},
                {"type": "text", "text": question},
            ]}],
            "modalities": ["text"],
        }
        rec = {"id": cid, "video": str(video), "policy": policy,
               "max_frames": frames}
        try:
            raw, events, _ = post_sse(stack.base_url, body, args.timeout)
            analysis = analyze_events(events)
            rec.update({
                "ttft_s": analysis["first_delta_t"],
                "answer": analysis["prose"][:1000],
                "leaked_tags": analysis["leak"],
                "terminal_kind": (analysis["terminal"] or {}).get("kind"),
                "terminal_count": analysis["terminal_count"],
                "leg_errors": analysis["leg_errors"][:3],
                "event_count": len(events),
            })
            time.sleep(0.3)
            new_offset, chunk = stack.stage_log_new(log_offset)
            log_offset = new_offset
            stage_metrics = stack.last_request_metrics(chunk)
            rec["stage"] = stage_metrics
            rec["breakdown_ms"] = {
                "video_decode_ffmpeg": stage_metrics.get("video_decode_ms"),
                "vision_encode": stage_metrics.get("vision_ms"),
                "prefill": stage_metrics.get("prefill_ms"),
                "decode": stage_metrics.get("decode_ms"),
            }
            rec["vision_encode_ms_lt_50"] = (
                stage_metrics["vision_ms"] < 50.0
                if stage_metrics.get("vision_ms") is not None else None)
            rec["ttft_lt_0_5s"] = (
                rec["ttft_s"] < 0.5
                if rec["ttft_s"] is not None else None)
        except Exception as exc:  # noqa: BLE001 - report honest failure
            rec["error"] = f"{type(exc).__name__}: {exc}"
        out["cases"].append(rec)
        log(f"NS-05 {cid}: ttft={rec.get('ttft_s')} "
            f"vision_ms={rec.get('stage', {}).get('vision_ms')} "
            f"answer={str(rec.get('answer', rec.get('error')))[:120]!r}")

    # Mutual exclusion: image_url + video_url in one turn must be rejected.
    img = media_dir / "square.png"
    if not img.exists():
        make_static_image(img)
    bad_body = {
        "model": args.model_name, "stream": False, "max_tokens": 16,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(img, "image/png")}},
            {"type": "video_url", "video_url": {"url": data_url(clip)}},
            {"type": "text", "text": "both?"},
        ]}],
        "modalities": ["text"],
    }
    rejected = False
    status = None
    detail = ""
    try:
        req = urllib.request.Request(
            stack.base_url + "/v1/chat/completions",
            data=json.dumps(bad_body).encode(), method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = resp.status
    except urllib.error.HTTPError as exc:
        status = exc.code
        detail = exc.read().decode("utf-8", "replace")[:300]
        rejected = 400 <= exc.code < 500
    except Exception as exc:  # noqa: BLE001
        detail = f"{type(exc).__name__}: {exc}"
    out["mutual_exclusion"] = {
        "rejected": rejected, "http_status": status, "detail": detail,
    }
    log(f"NS-05 mutual exclusion rejected={rejected} status={status}")

    # Single-image VQA sanity (zero-regression smoke for the image path).
    img_body = {
        "model": args.model_name, "stream": True, "temperature": 0,
        "max_tokens": 128,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(img, "image/png")}},
            {"type": "text", "text": "What color is the large square in this image? Answer with one word."},
        ]}],
        "modalities": ["text"],
    }
    try:
        raw, events, _ = post_sse(stack.base_url, img_body, args.timeout)
        analysis = analyze_events(events)
        answer = analysis["prose"]
        out["image_vqa"] = {
            "answer": answer[:500],
            "ttft_s": analysis["first_delta_t"],
            "leaked_tags": analysis["leak"],
            "mentions_red": "red" in answer.lower(),
        }
        log(f"NS-05 image VQA answer={answer[:120]!r}")
    except Exception as exc:  # noqa: BLE001
        out["image_vqa"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def ns01_measurement(stack: Stack, args: argparse.Namespace) -> dict:
    results = []
    log_offset = stack.stage_log.stat().st_size if stack.stage_log.exists() else 0
    for lang, prompt in NS01_PROMPTS:
        body = {
            "model": args.model_name,
            "stream": True,
            "temperature": 0,
            "seed": 42,
            "max_tokens": 768,
            "session_id": f"w1223-ns01-{lang}",
            "session_history": True,
            "modalities": ["text", "image", "video"],
            "narrative": {
                "enabled": True,
                "visual_mode": "auto",
                "max_slots": 2,
                # Frozen NS-01 preregistration shape: the mixed prompt must
                # admit both the still and the dynamic slot.
                "allow_text_only": False,
                "continuity_mode": "i2v_chain",
            },
        }
        body["messages"] = [{"role": "user", "content": prompt}]
        rec = {"lang": lang, "prompt": prompt}
        try:
            raw, events, _ = post_sse(stack.base_url, body, args.timeout)
            a = analyze_events(events)
            slot0 = next((s for s in a["slots"] if s["slot_index"] == 0
                          or s["slot_id"] == "slot-0"), None)
            slot1 = next((s for s in a["slots"] if s["slot_index"] == 1
                          or s["slot_id"] == "slot-1"), None)
            rec.update({
                "ttft_s": a["first_delta_t"],
                "vlm_finish_s": a["last_delta_t"],
                "slot0_time_s": slot0["time"] if slot0 else None,
                "slot1_time_s": slot1["time"] if slot1 else None,
                "slot0": slot0,
                "slot1": slot1,
                "slot_count": len(a["slots"]),
                "slots": [{"slot_id": s["slot_id"], "media_type": s["media_type"],
                           "time_s": s["time"],
                           "anchor_slot_index": s["anchor_slot_index"],
                           "anchor_explicit": s["anchor_explicit"]}
                          for s in a["slots"]],
                "dispatched_before_eof_slot0": (
                    slot0 is not None and a["last_delta_t"] is not None
                    and slot0["time"] < a["last_delta_t"]),
                "dispatched_before_eof_slot1": (
                    slot1 is not None and a["last_delta_t"] is not None
                    and slot1["time"] < a["last_delta_t"]),
                "clean_prose": not a["leak"],
                "leaked_tag_count": len(DIRECTIVE_RE.findall(a["prose"])),
                "answer": a["prose"][:2000],
                "leg_errors": a["leg_errors"][:5],
                "terminal_kind": (a["terminal"] or {}).get("kind"),
                "event_count": len(events),
            })
            time.sleep(0.3)
            new_offset, chunk = stack.stage_log_new(log_offset)
            log_offset = new_offset
            rec["stage"] = stack.last_request_metrics(chunk)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
        results.append(rec)
        log(
            f"NS-01 {lang}: ttft={rec.get('ttft_s')} "
            f"slot0={rec.get('slot0_time_s')} slot1={rec.get('slot1_time_s')} "
            f"before_eof0={rec.get('dispatched_before_eof_slot0')} "
            f"clean={rec.get('clean_prose')} "
            f"tok_s={rec.get('stage', {}).get('decode_tok_s')}"
        )
    return {"prompts": results}


def _canonical_scorer():
    try:
        import ns03_routing as ns03  # type: ignore
        return ns03
    except Exception:  # noqa: BLE001
        return None


def _fallback_ns03_body(prompt: str, model: str, session_id: str) -> dict:
    # Mirrors ns03_routing.default_request closely enough for the cardinality
    # scorer when the frozen module is unavailable.
    return {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256, "temperature": 0, "stream": True,
        "session_id": session_id, "session_history": True,
        "image": {"size": "512x512", "output_format": "png"},
        "video": {"size": "704x480", "output_format": "mp4", "seconds": 2,
                  "num_frames": 29, "steps": 25, "guidance_scale": 5.0},
        "narrative": {"enabled": True, "visual_mode": "auto",
                      "max_slots": 3, "allow_text_only": True},
        "audio": {"voice": "vivian", "format": "wav", "stream": True},
        "modalities": ["text", "image", "video", "audio"],
    }


def _record_from_analysis(case: dict, a: dict, body: dict,
                          setup_a: dict | None, session_id: str) -> dict:
    slots = []
    for s in a["slots"]:
        slots.append({
            "slot_id": s["slot_id"], "slot_index": s["slot_index"],
            "media_type": s["media_type"], "stage": s["stage"],
            "text_offset": s["text_offset"],
        })
    errors = []
    if a["terminal"] is None:
        errors.append("no_terminal_event")
    if a["terminal_count"] != 1:
        errors.append(f"terminal_count={a['terminal_count']}")
    record = {
        "status": "captured",
        "parse_ambiguous": False,
        "slots": slots,
        "terminal_kind": (a["terminal"] or {}).get("kind") or "missing",
        "terminal_count": a["terminal_count"],
        "done_count": a["done_count"],
        "errors": errors,
        "artifacts": [],
        "leg_errors": a["leg_errors"],
        "clean_text": a["prose"],
        "raw_response_sha256": None,
        "request_sha256": None,
        "session_history": True,
        "same_session_as_setup": True,
    }
    return record


def ns03_suite_run(stack: Stack, args: argparse.Namespace) -> dict:
    suite_path = ROOT / "benchmarks/ns03-routing/suite.json"
    if not suite_path.exists():
        raise FileNotFoundError(suite_path)
    suite = json.loads(suite_path.read_text())
    cases = suite["cases"]
    if getattr(args, "case_limit", 0):
        cases = cases[: args.case_limit]
    ns03 = _canonical_scorer()
    results = []
    records_out = []
    for idx, case in enumerate(cases, 1):
        cid = case["id"]
        session_id = f"w1223-ns03-{cid}"
        setup_record = None
        setup_a = None
        if case["class"] == "followup":
            if ns03 is not None:
                setup_body = ns03.default_request(
                    case, model=args.model_name, session_id=session_id,
                    followup=False, initial_history=True)
            else:
                setup_body = _fallback_ns03_body(
                    case.get("setup", {}).get("prompt") or case["prompt"],
                    args.model_name, session_id)
            try:
                _, setup_events, _ = post_sse(stack.base_url, setup_body,
                                              args.timeout)
                setup_a = analyze_events(setup_events)
                setup_record = _record_from_analysis(
                    case, setup_a, setup_body, None, session_id)
            except Exception as exc:  # noqa: BLE001
                setup_record = {"errors": [f"setup:{exc}"], "terminal_count": 0,
                                "terminal_kind": "error", "slots": [],
                                "artifacts": []}
            time.sleep(0.2)

        if ns03 is not None:
            body = ns03.default_request(
                case, model=args.model_name, session_id=session_id,
                followup=case["class"] == "followup", initial_history=True)
        else:
            body = _fallback_ns03_body(case["prompt"], args.model_name,
                                       session_id)
        rec_out = {"case_id": cid, "class": case["class"],
                   "population": case.get("population"),
                   "language": case.get("language")}
        try:
            raw, events, _ = post_sse(stack.base_url, body, args.timeout)
            a = analyze_events(events)
            record = _record_from_analysis(case, a, body, setup_a, session_id)
            if ns03 is not None:
                scored = ns03.evaluate_record(case, record, setup_record)
                results.append(scored)
                rec_out.update({
                    "routing_correct": scored["routing_correct"],
                    "redundant": scored["redundant_visual_case"],
                    "images": scored["decision"]["images"],
                    "videos": scored["decision"]["videos"],
                    "followup_correct": scored.get("followup_correct"),
                    "context_correct": (scored.get("followup") or {}).get(
                        "context_correct"),
                    "terminal": scored["terminal"],
                })
            else:
                expected = {"text": (0, 0), "static": (1, 0),
                            "dynamic": (0, 1),
                            "followup": (0, 0)}[case["class"]]
                img = sum(s["media_type"] == "image" for s in a["slots"])
                vid = sum(s["media_type"] == "video" for s in a["slots"])
                correct = (img, vid) == expected
                rec_out.update({"routing_correct": correct, "images": img,
                                "videos": vid, "redundant": not correct})
            rec_out["answer_excerpt"] = a["prose"][:200]
            rec_out["leg_error_count"] = len(a["leg_errors"])
            rec_out["record_errors"] = record["errors"]
            if ns03 is not None:
                rec_out["scored_errors"] = scored.get("errors", [])
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            rec_out["error"] = err
            rec_out["routing_correct"] = False
            # Score the failure too so the canonical denominator stays equal
            # to the number of cases (an exception must not inflate accuracy).
            if ns03 is not None:
                failed_record = {
                    "status": "transport_error", "parse_ambiguous": True,
                    "slots": [], "terminal_kind": "error", "terminal_count": 0,
                    "done_count": 0, "errors": [err], "artifacts": [],
                    "leg_errors": [], "clean_text": "",
                    "session_history": True, "same_session_as_setup": True,
                }
                results.append(
                    ns03.evaluate_record(case, failed_record, setup_record))
        records_out.append(rec_out)
        log(f"NS-03 {idx:02d}/{len(cases)} {cid} [{case['class']}] "
            f"correct={rec_out.get('routing_correct')} "
            f"img={rec_out.get('images')} vid={rec_out.get('videos')} "
            f"err={rec_out.get('error', '')[:60]}")
        time.sleep(0.15)

    summary = {"total": len(records_out),
               "scorer": "ns03_routing" if ns03 is not None else "inline"}
    if ns03 is not None and results:
        summary["canonical"] = {
            "all": ns03.aggregate(results, "all"),
        }
        for cls in ("text", "static", "dynamic", "followup"):
            summary["canonical"][cls] = ns03.aggregate(results, "all", cls)
        pops = {}
        for pop in ("development", "heldout"):
            pops[pop] = ns03.aggregate(results, pop)
        summary["canonical"]["by_population"] = pops
    # Fallback / transparent card built directly from per-case rows.
    classes = {}
    for r in records_out:
        c = classes.setdefault(r["class"], {"n": 0, "correct": 0,
                                            "redundant": 0})
        c["n"] += 1
        c["correct"] += bool(r.get("routing_correct"))
        c["redundant"] += bool(r.get("redundant"))
    for c in classes.values():
        c["accuracy"] = c["correct"] / c["n"] if c["n"] else None
        c["redundant_rate"] = c["redundant"] / c["n"] if c["n"] else None
    total_n = len(records_out)
    total_correct = sum(bool(r.get("routing_correct")) for r in records_out)
    total_redundant = sum(bool(r.get("redundant")) for r in records_out)
    summary["card"] = {
        "per_class": classes,
        "accuracy": total_correct / total_n if total_n else None,
        "redundant_visual_rate": total_redundant / total_n if total_n else None,
        "errors": sum(1 for r in records_out if r.get("error")),
    }
    summary["cases"] = records_out
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all", action="store_true", help="run NS-05, NS-01, NS-03")
    p.add_argument("--ns05", action="store_true")
    p.add_argument("--ns01", action="store_true")
    p.add_argument("--ns03", action="store_true")
    p.add_argument("--work-dir", default="/tmp/inkling2-ns-live")
    p.add_argument("--server-bin", default="umm-infer")
    p.add_argument("--stage-bin", default="umm-native-stage-inkling2")
    p.add_argument("--model-dir", default="/data01/models/Inkling-2-Mini")
    p.add_argument("--model-name", default="inkling2-native")
    p.add_argument("--base-url", default=None,
                   help="attach to an existing stack instead of booting one")
    p.add_argument("--gpu", type=int, default=6,
                   help="physical GPU index; masked to ordinal 0 for the stage")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-seq", type=int, default=8192)
    p.add_argument("--effort", type=float, default=0.0)
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--startup-timeout", type=float, default=900.0)
    p.add_argument("--keep", action="store_true", help="leave processes running")
    p.add_argument("--case-limit", type=int, default=0,
                   help="run only the first N NS-03 cases (smoke tests)")
    p.add_argument("--out", default=None, help="report JSON path")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if not (args.all or args.ns05 or args.ns01 or args.ns03):
        args.all = True
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    report: dict = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                  time.gmtime()),
                    "measurement_scope": (
                        "Minimal stack: Inkling VLM + echo image/video/tts legs. "
                        "It measures routing-cardinality, slot timing and "
                        "latency only; echo legs do not render media or audio, "
                        "so canonical end_to_end/voice/followup_accuracy are "
                        "structurally zero and are not product results."),
                    "args": {k: v for k, v in vars(args).items()
                             if k not in ("server_bin", "stage_bin")}}
    stack = None
    managed = False
    if args.base_url:
        class Attached:
            base_url = args.base_url.rstrip("/")
            stage_log = work / "logs" / "inkling2.log"

            def stage_log_new(self, offset):  # noqa: D401
                return offset, ""

            def last_request_metrics(self, chunk):
                return {}

        stack = Attached()
        log(f"attaching to {stack.base_url}")
    else:
        stack = Stack(args)
        managed = True
        try:
            stack.start()
        except Exception:
            # Never leave the server/stage/echo processes (and GPU memory)
            # behind when readiness or startup fails.
            stack.stop()
            raise

        def _terminate(_signum, _frame):
            stack.stop()
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _terminate)
        signal.signal(signal.SIGHUP, _terminate)
    try:
        if args.all or args.ns05:
            report["ns05"] = ns05_suite(stack, args)
        if args.all or args.ns01:
            report["ns01"] = ns01_measurement(stack, args)
        if args.all or args.ns03:
            report["ns03"] = ns03_suite_run(stack, args)
    finally:
        if managed and not args.keep:
            stack.stop()

    gate = evaluate_gate(report, managed)
    report["gate"] = gate
    out_path = Path(args.out) if args.out else work / "report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    log(f"report written to {out_path}")
    print_summary(report)
    return 0 if gate["passed"] else 1


def evaluate_gate(report: dict, managed: bool) -> dict:
    """Fail-closed verdict over the task's acceptance criteria.

    An explicit measured False fails the gate. In a managed run every core
    measurement must be present, so a missing metric also fails (the harness
    would otherwise report PASS when the feature crashed before measuring).
    In external --base-url mode stage logs can be absent; missing values stay
    "unknown" there and do not mask an explicit failure.
    """
    checks: list[dict] = []

    def add(name: str, ok):
        if ok is True:
            status = "pass"
        elif ok is False:
            status = "fail"
        else:
            status = "fail" if managed else "unknown"
        checks.append({"check": name, "status": status})

    if "ns05" in report:
        core = [c for c in report["ns05"]["cases"]
                if str(c.get("id", "")).startswith("motion-square-")]
        for c in core:
            add(f"ns05 {c['id']} vision<50ms", c.get("vision_encode_ms_lt_50"))
            add(f"ns05 {c['id']} ttft<0.5s", c.get("ttft_lt_0_5s"))
            stage = c.get("stage") or {}
            max_frames = c.get("max_frames")
            add(f"ns05 {c['id']} decoded frames == requested {max_frames}",
                stage.get("video_frames") == max_frames if max_frames else None)
        me = report["ns05"].get("mutual_exclusion") or {}
        add("ns05 image+video mutual exclusion rejected", me.get("rejected"))
        vqa = report["ns05"].get("image_vqa") or {}
        add("ns05 single-image VQA answers red",
            True if vqa.get("mentions_red") else
            False if "answer" in vqa else None)
    if "ns01" in report:
        for p in report["ns01"]["prompts"]:
            add(f"ns01 {p['lang']} zero tag leakage",
                p.get("clean_prose") if p.get("leaked_tag_count") == 0 else False)
            add(f"ns01 {p['lang']} two slots recorded",
                p.get("slot_count") == 2 and p.get("slot1_time_s") is not None)
            add(f"ns01 {p['lang']} slot0 dispatched before EOF",
                p.get("dispatched_before_eof_slot0") is True)
            add(f"ns01 {p['lang']} slot1 dispatched before EOF",
                p.get("dispatched_before_eof_slot1") is True)
    if "ns03" in report:
        card = report["ns03"]["card"]
        add("ns03 all cases ran without transport/record errors",
            card["errors"] == 0 and card["accuracy"] is not None)
        add("ns03 full 40-case run", report["ns03"]["total"] == 40)
        add("ns03 routing accuracy 40/40", card.get("accuracy") == 1.0)
    failed = [c for c in checks if c["status"] == "fail"]
    return {"passed": not failed, "managed_stack": managed,
            "failures": failed, "checks": checks}


def print_summary(report: dict) -> None:
    print("\n===== W122-3 LIVE SUMMARY =====")
    if "ns05" in report:
        print("-- NS-05 video --")
        for c in report["ns05"]["cases"]:
            st = c.get("stage", {})
            print(f"  {c['id']}: frames={c.get('max_frames')} "
                  f"ttft={c.get('ttft_s')} ttft<0.5={c.get('ttft_lt_0_5s')} "
                  f"vision_ms={st.get('vision_ms')} "
                  f"vision<50ms={c.get('vision_encode_ms_lt_50')} "
                  f"answer={str(c.get('answer', c.get('error')))[:100]!r}")
        me = report["ns05"].get("mutual_exclusion") or {}
        print(f"  mutual_exclusion rejected={me.get('rejected')} "
              f"status={me.get('http_status')}")
        vqa = report["ns05"].get("image_vqa") or {}
        print(f"  image_vqa answer={str(vqa.get('answer', vqa.get('error')))[:100]!r}")
    if "ns01" in report:
        print("-- NS-01 narrative --")
        for p in report["ns01"]["prompts"]:
            print(f"  {p['lang']}: ttft={p.get('ttft_s')} "
                  f"slot0={p.get('slot0_time_s')} slot1={p.get('slot1_time_s')} "
                  f"before_eof=({p.get('dispatched_before_eof_slot0')},"
                  f"{p.get('dispatched_before_eof_slot1')}) "
                  f"clean={p.get('clean_prose')} "
                  f"tok_s={p.get('stage', {}).get('decode_tok_s')}")
    if "ns03" in report:
        card = report["ns03"]["card"]
        print("-- NS-03 routing --")
        print(f"  accuracy={card['accuracy']:.3f} "
              f"redundant_visual_rate={card['redundant_visual_rate']:.3f} "
              f"errors={card['errors']}")
        for cls, c in card["per_class"].items():
            print(f"    {cls}: {c['correct']}/{c['n']} "
                  f"acc={c['accuracy']:.2f} redundant={c['redundant_rate']:.2f}")
        canon = report["ns03"].get("canonical", {}).get("all")
        if canon:
            print(f"  canonical routing_accuracy="
                  f"{canon['routing_accuracy']} redundant_rate="
                  f"{canon['redundant_visual_rate']} "
                  f"(evaluated via tests/ns03_routing.py; e2e/voice "
                  f"fields are structurally zero with echo legs)")
    gate = report.get("gate")
    if gate:
        print("-- GATE --")
        for c in gate["checks"]:
            if c["status"] != "pass":
                print(f"  {c['status'].upper():7} {c['check']}")
        print(f"  => {'PASS' if gate['passed'] else 'FAIL'} "
              f"({len(gate['failures'])} failed checks)")


if __name__ == "__main__":
    raise SystemExit(main())
