#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal Embodied & Screen Agent Harness SDK for ummInfer /v1/realtime.

Connects any real-time environment (ViZDoom, Gymnasium, OSWorld, desktop) to the
pure C++/CUDA ummInfer full-duplex control plane using only stdlib + Pillow +
websockets.

Protocol primitives exposed:
  - O(1) visual_shared KV memory + single-pass fused frame+query prefill
  - Orthogonal motor / io / control channels with monotonic action_epoch
  - Natural channel preemption and client-side world-state invalidation
  - Blocking turn-based baseline vs. full-duplex async harness comparison
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image
import websockets


@dataclass
class HarnessConfig:
    ws_url: str = "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native"
    model: str = "deepseek-v41-native"
    api_key: str = ""
    system_prompt: str = ""
    screen_width: int = 320
    screen_height: int = 240
    jpeg_quality: int = 75
    visual_budget_tokens: int = 4096
    max_new_tokens: int = 48
    max_steps: int = 400
    reasoning_effort: str = "none"
    skill_profile: str = "reflex"
    duplex: bool = True
    async_tools: bool = True
    fuse_frame_query: bool = True
    action_preemption: bool = True
    action_ttl_ms: int = 4000
    recv_timeout_s: float = 30.0


@dataclass
class ControlStep:
    batch_id: str = ""
    action_epoch: int = 0
    commands: List[Dict[str, Any]] = field(default_factory=list)
    cancelled: List[Dict[str, Any]] = field(default_factory=list)
    preempted_epochs: List[int] = field(default_factory=list)
    assistant_text: str = ""
    latency_ms: float = 0.0
    error: Optional[str] = None


def encode_frame_data_url(
    rgb_array_or_image: Any,
    width: int = 320,
    height: int = 240,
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


class UmmInferHarness:
    """Async client for the ummInfer /v1/realtime embodied control plane."""

    def __init__(self, config: HarnessConfig) -> None:
        self.cfg = config
        self._ws: Any = None
        self._turn: int = 0
        self._last_batch_id: str = ""

    async def __aenter__(self) -> "UmmInferHarness":
        await self.connect()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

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
        session_cfg: Dict[str, Any] = {
            "input_audio_format": "pcm16",
            "turn_detection": None,
            "audio_output": None,
            "reasoning_effort": self.cfg.reasoning_effort,
            "max_new_tokens": self.cfg.max_new_tokens,
            "computer_use": {
                "enabled": True,
                "async_tools": bool(self.cfg.duplex and self.cfg.async_tools),
                "fuse_frame_query": bool(self.cfg.duplex and self.cfg.fuse_frame_query),
                "compact_action_tags": bool(self.cfg.duplex),
                "action_preemption": bool(self.cfg.duplex and self.cfg.action_preemption),
                "action_ttl_ms": self.cfg.action_ttl_ms,
                "skill_profile": self.cfg.skill_profile,
                "screen_width": self.cfg.screen_width,
                "screen_height": self.cfg.screen_height,
                "visual_budget_tokens": self.cfg.visual_budget_tokens,
                "max_steps": self.cfg.max_steps,
            },
        }
        await self._ws.send(json.dumps({"type": "session.update", "session": session_cfg}))
        while True:
            ev = json.loads(await self._ws.recv())
            if ev.get("type") in ("transcription_session.updated", "session.updated", "error"):
                return ev

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def push_frame(self, frame: Any) -> None:
        """Stream a live visual frame into the O(1) visual_shared KV window."""
        assert self._ws is not None
        data_url = encode_frame_data_url(
            frame, self.cfg.screen_width, self.cfg.screen_height, self.cfg.jpeg_quality
        )
        await self._ws.send(
            json.dumps({"type": "input_screen_frame", "image": data_url})
        )

    async def step(
        self,
        frame: Any,
        observation_text: str,
        prev_results: Optional[List[Dict[str, Any]]] = None,
        aborted: bool = False,
    ) -> ControlStep:
        """Run one perception-to-action cycle.

        Turn 0 submits an initial frame + task prompt. Subsequent turns fuse the
        newest frame with structured execution/invalidation feedback in a single
        `computer.command.results` packet when `duplex=True`, or send a separate
        two-step `input_screen_frame` + `input_text` round-trip when `duplex=False`.
        """
        assert self._ws is not None
        data_url = encode_frame_data_url(
            frame, self.cfg.screen_width, self.cfg.screen_height, self.cfg.jpeg_quality
        )
        t0 = time.perf_counter()

        if self._turn == 0 or not self._last_batch_id:
            prompt = (
                f"{self.cfg.system_prompt}\n{observation_text}"
                if (self._turn == 0 and self.cfg.system_prompt)
                else observation_text
            )
            await self._ws.send(
                json.dumps({"type": "input_screen_frame", "image": data_url})
            )
            await self._ws.send(
                json.dumps({"type": "input_text", "text": prompt})
            )
        elif self.cfg.duplex:
            results = prev_results if prev_results is not None else [
                {"kind": "state", "ok": True, "detail": observation_text}
            ]
            await self._ws.send(
                json.dumps(
                    {
                        "type": "computer.command.results",
                        "batch_id": self._last_batch_id,
                        "aborted": aborted,
                        "has_done": False,
                        "image": data_url,
                        "results": results,
                    }
                )
            )
        else:
            # Blocking turn-based baseline: separate unfused frame upload followed
            # by computer.command.results without fused image.
            results = prev_results if prev_results is not None else [
                {"kind": "state", "ok": True, "detail": observation_text}
            ]
            await self._ws.send(
                json.dumps({"type": "input_screen_frame", "image": data_url})
            )
            await self._ws.send(
                json.dumps(
                    {
                        "type": "computer.command.results",
                        "batch_id": self._last_batch_id,
                        "aborted": aborted,
                        "has_done": False,
                        "results": results,
                    }
                )
            )

        out = ControlStep()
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
                out.commands.extend(ev.get("commands", []))
                if out.batch_id:
                    self._last_batch_id = out.batch_id
            elif etype == "computer.action.cancelled":
                out.cancelled.append(ev)
                if "action_epoch" in ev:
                    out.preempted_epochs.append(int(ev["action_epoch"]))
            elif etype in ("response.text.delta", "response.output_text.delta"):
                text_parts.append(ev.get("delta", ""))
            elif etype in ("response.done", "response.completed"):
                break
            elif etype == "error":
                out.error = ev.get("message") or json.dumps(ev)
                break
            _ = remaining

        out.assistant_text = "".join(text_parts).strip()
        out.latency_ms = (time.perf_counter() - t0) * 1000.0
        self._turn += 1
        return out
