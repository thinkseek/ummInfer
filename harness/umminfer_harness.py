#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""True Async Full-Duplex Embodied & Screen Agent Harness SDK for ummInfer.

Speaks the exact C++20 `/v1/realtime` control-plane wire protocol using only
stdlib + Pillow + websockets.

Supported control-plane features:
  - `skill_profile="embodied"` + caller-supplied `computer_use.instructions`
    (zero macOS desktop prompt bloat; unconfounded blocking vs. duplex ablations)
  - O(1) `visual_shared` KV memory + single-pass fused frame+results prefill
  - True concurrent WebSocket reader + real `computer.action.cancel` preemption
  - Monotonic `action_epoch` tracking & stale-action dropping
  - Real `status="running"` async ACKs (pipelining next VLM turn with active motor)
  - Real `status="invalidated"` world-state invalidation feedback
  - Optional `single_token_action=True` ultra-low-latency 1-token reflex mode
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from PIL import Image
import websockets


@dataclass
class HarnessConfig:
    ws_url: str = "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native"
    model: str = "deepseek-v41-native"
    api_key: str = ""
    system_prompt: str = ""
    screen_width: int = 160
    screen_height: int = 120
    jpeg_quality: int = 75
    visual_budget_tokens: int = 4096
    max_new_tokens: int = 20
    max_steps: int = 600
    reasoning_effort: str = "none"
    skill_profile: str = "embodied"
    duplex: bool = True
    async_tools: bool = True
    fuse_frame_query: bool = True
    compact_action_tags: bool = True
    single_token_action: bool = False
    action_preemption: bool = True
    action_ttl_ms: int = 2000
    recv_timeout_s: float = 25.0


@dataclass
class ActionBatch:
    batch_id: str = ""
    action_epoch: int = 0
    channel: str = "motor"
    commands: List[Dict[str, Any]] = field(default_factory=list)
    supersedes: List[str] = field(default_factory=list)
    assistant_text: str = ""
    latency_ms: float = 0.0
    received_at: float = 0.0
    error: Optional[str] = None


def encode_frame_data_url(
    rgb_array_or_image: Any,
    width: int = 160,
    height: int = 120,
    quality: int = 75,
) -> str:
    """Encode an HxWx3 numpy array or PIL Image to a compact JPEG data URL."""
    img = (
        rgb_array_or_image
        if isinstance(rgb_array_or_image, Image.Image)
        else Image.fromarray(rgb_array_or_image)
    )
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_frame_l1_delta(prev_rgb: Any, curr_rgb: Any) -> float:
    """Mean normalized [0..1] pixel delta for pure-pixel stall invalidation.

    Detects when a locomotion command stops making visual progress (e.g. walking
    into a wall) without reading hidden simulator coordinates.
    """
    if prev_rgb is None or curr_rgb is None:
        return 1.0
    a = prev_rgb.astype("float32") if hasattr(prev_rgb, "astype") else None
    b = curr_rgb.astype("float32") if hasattr(curr_rgb, "astype") else None
    if a is None or b is None or a.shape != b.shape:
        return 1.0
    return float(abs(a - b).mean() / 255.0)


@dataclass
class ActionDwellGuard:
    """Minimum-dwell hysteresis filter preventing sub-100ms motor chattering.

    In ultra-fast 1-token reflex loops (~50-65 ms), reversing lateral commands
    every turn causes micro-oscillation in place instead of physical displacement.
    Setting `min_dwell_ms` (e.g. 140 ms) holds opposing motor commands briefly
    while still allowing immediate non-opposing actions (such as firing).
    """

    min_dwell_ms: float = 0.0
    opposing_pairs: tuple[tuple[str, str], ...] = (
        ("left", "right"),
        ("a", "d"),
        ("up", "down"),
        ("w", "s"),
    )
    _active_key: str = "noop"
    _started_at: float = 0.0

    def filter(self, proposed_key: str, now_s: Optional[float] = None) -> str:
        t = time.perf_counter() if now_s is None else now_s
        if self.min_dwell_ms <= 0.0 or proposed_key == self._active_key:
            self._active_key = proposed_key
            if self._started_at <= 0.0:
                self._started_at = t
            return proposed_key
        elapsed_ms = (t - self._started_at) * 1000.0
        is_opposite = any(
            (self._active_key == a and proposed_key == b)
            or (self._active_key == b and proposed_key == a)
            for a, b in self.opposing_pairs
        )
        if is_opposite and elapsed_ms < self.min_dwell_ms:
            return self._active_key
        self._active_key = proposed_key
        self._started_at = t
        return proposed_key


class UmmInferHarness:
    """Async client for the ummInfer /v1/realtime embodied control plane.

    Supports both:
      1. `step_blocking(...)`: unconfounded turn-based blocking round-trip.
      2. True concurrent full-duplex streaming (`start_duplex_reader`,
         `send_initial`, `send_running_ack`, `send_invalidated`, `send_completed`),
         where a background reader receives `computer.commands` and
         `computer.action.cancel` asynchronously while the environment runs on
         its own real-time wall clock.
    """

    def __init__(self, config: HarnessConfig) -> None:
        self.cfg = config
        self._ws: Any = None
        self._send_lock = asyncio.Lock()
        self._turn: int = 0
        self._last_batch_id: str = ""

        # Live full-duplex control-plane telemetry & synchronization
        self.current_epoch: int = 0
        self.server_preemptions: int = 0
        self.cancelled_batches: set[str] = set()
        self.invalidations_sent: int = 0
        self.turn_in_flight: bool = False
        self._turn_sent_at: float = 0.0
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._on_action: Optional[Callable[[ActionBatch], None]] = None
        self._on_cancel: Optional[Callable[[Dict[str, Any]], None]] = None
        self._text_buf: List[str] = []
        self._pending_batch: Optional[ActionBatch] = None
        self._last_error: Optional[str] = None

    async def __aenter__(self) -> "UmmInferHarness":
        await self.connect()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def _send_json(self, payload: Dict[str, Any]) -> None:
        assert self._ws is not None
        async with self._send_lock:
            await self._ws.send(json.dumps(payload))

    async def connect(self) -> Dict[str, Any]:
        headers = (
            {"Authorization": f"Bearer {self.cfg.api_key}"}
            if self.cfg.api_key
            else None
        )
        url = self.cfg.ws_url
        if "intent=" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}intent=transcription&model={self.cfg.model}"
        self._ws = await websockets.connect(
            url,
            additional_headers=headers,
            max_size=32 * 1024 * 1024,
            ping_interval=None,
            compression=None,
            proxy=None,
        )
        cu: Dict[str, Any] = {
            "enabled": True,
            "async_tools": bool(self.cfg.duplex and self.cfg.async_tools),
            "fuse_frame_query": bool(self.cfg.duplex and self.cfg.fuse_frame_query),
            "compact_action_tags": bool(self.cfg.compact_action_tags),
            "single_token_action": bool(self.cfg.single_token_action),
            "action_preemption": bool(self.cfg.duplex and self.cfg.action_preemption),
            "action_ttl_ms": self.cfg.action_ttl_ms,
            "skill_profile": self.cfg.skill_profile,
            "screen_width": self.cfg.screen_width,
            "screen_height": self.cfg.screen_height,
            "visual_budget_tokens": self.cfg.visual_budget_tokens,
            "max_steps": self.cfg.max_steps,
        }
        if self.cfg.system_prompt:
            cu["instructions"] = self.cfg.system_prompt
        session_cfg: Dict[str, Any] = {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": self.cfg.reasoning_effort,
            "max_new_tokens": 1 if self.cfg.single_token_action else self.cfg.max_new_tokens,
            "computer_use": cu,
        }
        await self._send_json({"type": "session.update", "session": session_cfg})
        while True:
            raw = await asyncio.wait_for(self._ws.recv(), timeout=self.cfg.recv_timeout_s)
            ev = json.loads(raw)
            if ev.get("type") in ("transcription_session.updated", "session.updated", "error"):
                return ev

    async def close(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
            self._reader_task = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    # ------------------------------------------------------------------
    # Unconfounded Turn-Based Blocking Path (`duplex=False`)
    # ------------------------------------------------------------------
    async def step_blocking(
        self,
        frame: Any,
        observation_text: str,
        prev_results: Optional[List[Dict[str, Any]]] = None,
    ) -> ActionBatch:
        """Blocking turn-based cycle (unfused frame upload -> feedback -> wait)."""
        assert self._ws is not None
        data_url = encode_frame_data_url(
            frame, self.cfg.screen_width, self.cfg.screen_height, self.cfg.jpeg_quality
        )
        t0 = time.perf_counter()

        await self._send_json({"type": "input_screen_frame", "image": data_url})
        if self._turn == 0 or not self._last_batch_id:
            await self._send_json({"type": "input_text", "text": observation_text})
        else:
            results = prev_results if prev_results is not None else [
                {"kind": "press", "ok": True, "status": "ok", "summary": observation_text}
            ]
            await self._send_json(
                {
                    "type": "computer.command.results",
                    "batch_id": self._last_batch_id,
                    "aborted": False,
                    "has_done": False,
                    "screen_changed": True,
                    "results": results,
                }
            )

        out = ActionBatch()
        text_parts: List[str] = []
        deadline = time.perf_counter() + self.cfg.recv_timeout_s
        while time.perf_counter() < deadline:
            remaining = max(0.1, deadline - time.perf_counter())
            try:
                raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
            except Exception as exc:
                out.error = str(exc)
                break
            ev = json.loads(raw)
            etype = ev.get("type", "")
            if etype == "computer.commands":
                out.batch_id = ev.get("batch_id", "")
                out.action_epoch = int(ev.get("action_epoch", 0))
                out.channel = ev.get("channel", "motor")
                out.commands.extend(ev.get("commands", []))
                out.supersedes.extend(ev.get("supersedes", []))
                if out.batch_id:
                    self._last_batch_id = out.batch_id
                if out.action_epoch > self.current_epoch:
                    self.current_epoch = out.action_epoch
            elif etype == "computer.action.cancel":
                self.server_preemptions += 1
                for bid in ev.get("batch_ids", []):
                    self.cancelled_batches.add(bid)
            elif etype in ("response.text.delta", "response.output_text.delta"):
                text_parts.append(ev.get("text", "") or ev.get("delta", ""))
            elif etype in ("response.done", "response.completed"):
                break
            elif etype == "error":
                out.error = ev.get("message") or json.dumps(ev)
                break

        out.assistant_text = "".join(text_parts).strip()
        out.latency_ms = (time.perf_counter() - t0) * 1000.0
        out.received_at = time.perf_counter()
        self._turn += 1
        return out

    # ------------------------------------------------------------------
    # True Concurrent Full-Duplex Path (`duplex=True`)
    # ------------------------------------------------------------------
    def start_duplex_reader(
        self,
        on_action: Callable[[ActionBatch], None],
        on_cancel: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        """Start background WebSocket listener for non-blocking full-duplex control."""
        self._on_action = on_action
        self._on_cancel = on_cancel
        self._reader_task = asyncio.create_task(self._duplex_reader_loop())

    async def _duplex_reader_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                ev = json.loads(raw)
                etype = ev.get("type", "")
                if etype == "computer.action.cancel":
                    self.server_preemptions += 1
                    for bid in ev.get("batch_ids", []):
                        self.cancelled_batches.add(bid)
                    ep = int(ev.get("action_epoch", 0))
                    if ep > self.current_epoch:
                        self.current_epoch = ep
                    if self._on_cancel is not None:
                        self._on_cancel(ev)
                elif etype == "computer.commands":
                    now = time.perf_counter()
                    ep = int(ev.get("action_epoch", 0))
                    if ep > self.current_epoch:
                        self.current_epoch = ep
                    bid = ev.get("batch_id", "")
                    if bid:
                        self._last_batch_id = bid
                    batch = ActionBatch(
                        batch_id=bid,
                        action_epoch=ep,
                        channel=ev.get("channel", "motor"),
                        commands=list(ev.get("commands", [])),
                        supersedes=list(ev.get("supersedes", [])),
                        assistant_text="".join(self._text_buf).strip(),
                        latency_ms=(now - self._turn_sent_at) * 1000.0
                        if self._turn_sent_at > 0
                        else 0.0,
                        received_at=now,
                    )
                    self._pending_batch = batch
                    # Dispatch motor action IMMEDIATELY on arrival (even before response.completed!)
                    if self._on_action is not None:
                        self._on_action(batch)
                elif etype in ("response.text.delta", "response.output_text.delta"):
                    self._text_buf.append(ev.get("text", "") or ev.get("delta", ""))
                elif etype in ("response.done", "response.completed"):
                    if self._pending_batch is None:
                        now = time.perf_counter()
                        fallback = ActionBatch(
                            batch_id=self._last_batch_id,
                            action_epoch=self.current_epoch,
                            assistant_text="".join(self._text_buf).strip(),
                            latency_ms=(now - self._turn_sent_at) * 1000.0
                            if self._turn_sent_at > 0
                            else 0.0,
                            received_at=now,
                        )
                        if self._on_action is not None:
                            self._on_action(fallback)
                    self._pending_batch = None
                    self._text_buf.clear()
                    self.turn_in_flight = False
                elif etype == "error":
                    self._last_error = ev.get("message") or json.dumps(ev)
                    self._pending_batch = None
                    self._text_buf.clear()
                    self.turn_in_flight = False
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._last_error = str(exc)
            self.turn_in_flight = False

    async def send_initial(self, frame: Any, observation_text: str) -> None:
        """Start Turn 0 with initial screen frame + observation prompt."""
        data_url = encode_frame_data_url(
            frame, self.cfg.screen_width, self.cfg.screen_height, self.cfg.jpeg_quality
        )
        self.turn_in_flight = True
        self._turn_sent_at = time.perf_counter()
        self._turn += 1
        await self._send_json({"type": "input_screen_frame", "image": data_url})
        await self._send_json({"type": "input_text", "text": observation_text})

    async def push_frame(self, frame: Any, trigger_turn: bool = False) -> None:
        """Stream a live visual frame into the O(1) visual_shared KV window."""
        data_url = encode_frame_data_url(
            frame, self.cfg.screen_width, self.cfg.screen_height, self.cfg.jpeg_quality
        )
        if trigger_turn:
            self.turn_in_flight = True
            self._turn_sent_at = time.perf_counter()
            self._turn += 1
        await self._send_json(
            {
                "type": "input_screen_frame",
                "image": data_url,
                "trigger_turn": trigger_turn,
            }
        )

    async def send_results_fused(
        self,
        batch_id: str,
        frame: Any,
        status: str,
        summary: str,
        reason: str = "",
        kind: str = "press",
    ) -> None:
        """Send fused frame + action status (`running`, `ok`, or `invalidated`).

        When `status="running"`, the server keeps `batch_id` in `async_in_flight`
        and immediately starts the next perception turn concurrently; when that
        turn returns a newer motor command, the server emits a real
        `computer.action.cancel` preemption event for `batch_id`.
        """
        data_url = encode_frame_data_url(
            frame, self.cfg.screen_width, self.cfg.screen_height, self.cfg.jpeg_quality
        )
        rec: Dict[str, Any] = {
            "kind": kind,
            "ok": status in ("ok", "running"),
            "status": status,
            "summary": summary,
        }
        if reason:
            rec["reason"] = reason
        if status == "invalidated":
            self.invalidations_sent += 1
        self.turn_in_flight = True
        self._turn_sent_at = time.perf_counter()
        self._turn += 1
        await self._send_json(
            {
                "type": "computer.command.results",
                "batch_id": batch_id,
                "aborted": False,
                "has_done": False,
                "screen_changed": True,
                "image": data_url,
                "results": [rec],
            }
        )
