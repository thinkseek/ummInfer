#!/usr/bin/env python3
"""True wall-clock 1920x1080 CDP screencast recorder for Playwright Chrome pages.

Uses Chrome DevTools Protocol `Page.startScreencast` so we get crisp native 1920x1080 frames
tagged with exact monotonic wall-clock timestamps (zero Playwright ffmpeg dependency, zero VP8 blur).
"""
import asyncio
import base64
import json
import time
from pathlib import Path


class CdpRecorder:
    def __init__(self, out_dir: Path, quality: int = 90):
        self.out_dir = Path(out_dir)
        self.frames_dir = self.out_dir / "cdp_frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        for old in self.frames_dir.glob("*.jpg"):
            old.unlink()
        self.quality = quality
        self.cdp = None
        self.t0 = 0.0
        self.index = []
        self._running = False
        self._count = 0

    async def start(self, page):
        self.cdp = await page.context.new_cdp_session(page)
        self.t0 = time.monotonic()
        self._running = True

        def _on_frame(params):
            if not self._running:
                return
            t = round(time.monotonic() - self.t0, 4)
            sid = params.get("sessionId")
            data = params.get("data", "")
            if data:
                idx = self._count
                self._count += 1
                fname = f"f_{idx:06d}.jpg"
                (self.frames_dir / fname).write_bytes(base64.b64decode(data))
                self.index.append({"t": t, "file": fname})
            if sid is not None:
                asyncio.create_task(self._ack(sid))

        self.cdp.on("Page.screencastFrame", _on_frame)
        await self.cdp.send("Page.startScreencast", {
            "format": "jpeg",
            "quality": self.quality,
            "maxWidth": 1920,
            "maxHeight": 1080,
            "everyNthFrame": 1,
        })

    async def _ack(self, sid):
        try:
            await self.cdp.send("Page.screencastFrameAck", {"sessionId": sid})
        except Exception:
            pass

    async def snapshot(self, page):
        """Force-capture a timestamped frame (useful right before/after static beats)."""
        if not self._running:
            return
        t = round(time.monotonic() - self.t0, 4)
        jpg = await page.screenshot(type="jpeg", quality=self.quality)
        idx = self._count
        self._count += 1
        fname = f"f_{idx:06d}.jpg"
        (self.frames_dir / fname).write_bytes(jpg)
        self.index.append({"t": t, "file": fname})

    def now(self) -> float:
        return time.monotonic() - self.t0

    async def stop(self) -> Path:
        self._running = False
        try:
            if self.cdp is not None:
                await self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        self.index.sort(key=lambda x: x["t"])
        meta_path = self.out_dir / "cdp_frames.json"
        meta_path.write_text(json.dumps({
            "duration_s": round(self.now(), 3),
            "frame_count": len(self.index),
            "frames_dir": str(self.frames_dir),
            "frames": self.index,
        }, indent=2))
        return meta_path
