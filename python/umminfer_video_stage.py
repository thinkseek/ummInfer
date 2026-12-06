#!/usr/bin/env python3
"""Replaceable real video generation stage for the ummInfer UnifiedEngine.

Speaks the native ZeroMQ + MessagePack stage protocol (`stage_ready`, `submit`,
`abort`, `shutdown`, `complete`) so any local Diffusers video checkpoint (for
example Wan2.2-TI2V-5B-Diffusers or Wan2.1-T2V-1.3B-Diffusers) or an authorized
OpenAI-compatible `/v1/videos` upstream plugs into `umm-infer serve
--video-entry video --video-entry-endpoint ipc://...` without changing the
C++ control plane.

The transport, cancellation and heartbeat machinery lives in
:mod:`umminfer_stage_runtime`; this module keeps only the video request
contract, frame alignment and its two backends.
"""

import argparse
import base64
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

_PYTHON_DIR = str(Path(__file__).resolve().parent)
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from umminfer_stage_runtime import (
    MAX_VIDEO_ARTIFACT_BYTES,
    ExternalStageServer,
    RequestAborted,
    align_frame_count,
    detect_model_revision,
    encode_frames_mp4,
    is_valid_mp4_header,
    pack_message,
    parse_size,
    unpack_message,
)


@dataclass(frozen=True)
class VideoRequest:
    prompt: str
    width: int
    height: int
    seconds: int
    fps: int
    num_frames: int
    steps: int
    guidance_scale: float
    seed: int | None
    negative_prompt: str
    output_format: str
    init_image_bytes: bytes | None = None


@dataclass(frozen=True)
class VideoGenerationResult:
    mp4_bytes: bytes
    width: int
    height: int
    fps: int
    frames: int
    seconds: float
    model: str
    revision: str
    elapsed_s: float


class DiffusersVideoBackend:
    """Real local Diffusers video backend (Wan2.2 / Wan2.1 / DiffusionPipeline)."""

    def __init__(self, model_path, gpu=0, model_id=None, revision=None,
                 ffmpeg_bin="ffmpeg"):
        self.model_path = str(model_path)
        self.gpu = int(gpu)
        self.model_id = model_id or Path(self.model_path).name
        self.revision = detect_model_revision(self.model_path, revision)
        self.ffmpeg_bin = ffmpeg_bin
        self.pipe = None
        self.device = None
        self.spatial_align = 32
        self.temporal_stride = 4

    def load(self):
        if self.pipe is not None:
            return
        import torch
        import diffusers

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for diffusers video backend")
        if self.gpu < 0 or self.gpu >= torch.cuda.device_count():
            raise RuntimeError(
                f"requested --gpu {self.gpu} out of range (device_count={torch.cuda.device_count()})")
        self.device = torch.device(f"cuda:{self.gpu}")
        torch.cuda.set_device(self.device)

        model_index = Path(self.model_path) / "model_index.json"
        class_name = None
        if model_index.is_file():
            meta = json.loads(model_index.read_text(encoding="utf-8"))
            class_name = meta.get("_class_name")

        if class_name == "WanPipeline" and hasattr(diffusers, "WanPipeline"):
            vae = diffusers.AutoencoderKLWan.from_pretrained(
                self.model_path, subfolder="vae", torch_dtype=torch.float32)
            self.pipe = diffusers.WanPipeline.from_pretrained(
                self.model_path, vae=vae, torch_dtype=torch.bfloat16)
            scale_spatial = getattr(self.pipe, "vae_scale_factor_spatial", 8)
            patch = 1
            if hasattr(self.pipe, "transformer") and hasattr(self.pipe.transformer, "config"):
                patch_size = getattr(self.pipe.transformer.config, "patch_size", (1, 2, 2))
                if isinstance(patch_size, (list, tuple)) and len(patch_size) >= 2:
                    patch = int(patch_size[-1])
            self.spatial_align = max(16, int(scale_spatial) * patch)
            self.temporal_stride = int(getattr(self.pipe, "vae_scale_factor_temporal", 4))
        else:
            self.pipe = diffusers.DiffusionPipeline.from_pretrained(
                self.model_path, torch_dtype=torch.bfloat16)
            self.spatial_align = 16
            self.temporal_stride = 4

        self.pipe.to(self.device)
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)

    def generate(self, req: VideoRequest, abort_flag: threading.Event) -> VideoGenerationResult:
        import numpy as np
        import torch

        if abort_flag.is_set():
            raise RequestAborted("aborted before diffusion started")

        started = time.perf_counter()
        generator = None
        if req.seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(req.seed))

        def on_step_end(pipe, step_index, timestep, callback_kwargs):
            if abort_flag.is_set():
                pipe._interrupt = True
                raise RequestAborted(
                    f"aborted at denoising step {step_index + 1}/{req.steps}")
            return callback_kwargs

        kwargs = {
            "prompt": req.prompt,
            "height": req.height,
            "width": req.width,
            "num_frames": req.num_frames,
            "num_inference_steps": req.steps,
            "guidance_scale": req.guidance_scale,
            "callback_on_step_end": on_step_end,
            "output_type": "np",
        }
        if req.init_image_bytes is not None:
            from PIL import Image
            with Image.open(io.BytesIO(req.init_image_bytes)) as source_image:
                kwargs["image"] = source_image.convert("RGB")
        if req.negative_prompt:
            kwargs["negative_prompt"] = req.negative_prompt
        if generator is not None:
            kwargs["generator"] = generator

        try:
            with torch.inference_mode():
                output = self.pipe(**kwargs)
            if abort_flag.is_set():
                raise RequestAborted("aborted after diffusion completed")
            frames = output.frames[0]
            if isinstance(frames, np.ndarray) and frames.ndim == 4:
                frame_list = [frames[i] for i in range(frames.shape[0])]
            else:
                frame_list = list(frames)
            mp4_bytes, width, height = encode_frames_mp4(
                frame_list, req.fps, abort_flag=abort_flag,
                ffmpeg_bin=self.ffmpeg_bin)
            if len(mp4_bytes) > MAX_VIDEO_ARTIFACT_BYTES:
                raise RuntimeError(
                    f"encoded MP4 ({len(mp4_bytes)} bytes) exceeds {MAX_VIDEO_ARTIFACT_BYTES} byte limit")
            elapsed_s = time.perf_counter() - started
            actual_frames = len(frame_list)
            return VideoGenerationResult(
                mp4_bytes=mp4_bytes,
                width=width,
                height=height,
                fps=req.fps,
                frames=actual_frames,
                seconds=round(actual_frames / float(req.fps), 3),
                model=self.model_id,
                revision=self.revision,
                elapsed_s=elapsed_s,
            )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class UpstreamVideoBackend:
    """Replaceable external OpenAI-compatible `/v1/videos` upstream adapter."""

    def __init__(self, base_url, model, api_key="", revision=None,
                 poll_interval_s=1.0, timeout_s=540.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("UMMINFER_UPSTREAM_API_KEY", "")
        self.revision = revision or "UNKNOWN"
        self.poll_interval_s = float(poll_interval_s)
        self.timeout_s = float(timeout_s)
        self.spatial_align = 16
        self.temporal_stride = 1

    def load(self):
        if not self.base_url:
            raise ValueError("upstream backend requires --upstream-base-url")
        if not self.model:
            raise ValueError("upstream backend requires --upstream-model")

    def _request(self, method, path, body=None, timeout=30.0):
        url = f"{self.base_url}{path}"
        headers = {}
        data = None
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()

    def _delete_best_effort(self, job_id):
        try:
            self._request("DELETE", f"/v1/videos/{urllib.parse.quote(job_id)}", timeout=10.0)
        except Exception:
            pass

    def generate(self, req: VideoRequest, abort_flag: threading.Event) -> VideoGenerationResult:
        if req.init_image_bytes is not None:
            raise ValueError("upstream video backend does not support I2V init images")
        if abort_flag.is_set():
            raise RequestAborted("aborted before upstream submission")
        started = time.perf_counter()
        create_body = {
            "model": self.model,
            "prompt": req.prompt,
            "size": f"{req.width}x{req.height}",
            "seconds": req.seconds,
            "fps": req.fps,
        }
        if req.seed is not None:
            create_body["seed"] = req.seed
        _, raw = self._request("POST", "/v1/videos", body=create_body, timeout=60.0)
        job = json.loads(raw.decode("utf-8"))
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise RuntimeError("upstream /v1/videos returned no job id")

        deadline = time.monotonic() + self.timeout_s
        while True:
            if abort_flag.is_set():
                self._delete_best_effort(job_id)
                raise RequestAborted(f"aborted upstream video job {job_id}")
            if time.monotonic() >= deadline:
                self._delete_best_effort(job_id)
                raise RuntimeError(f"upstream video job {job_id} timed out")
            status = str(job.get("status", "")).lower()
            if status in ("completed", "succeeded"):
                break
            if status in ("failed", "cancelled", "canceled", "expired"):
                err = job.get("error") or status
                raise RuntimeError(f"upstream video job {job_id} {status}: {err}")
            time.sleep(min(self.poll_interval_s, 0.25))
            _, raw = self._request("GET", f"/v1/videos/{urllib.parse.quote(job_id)}", timeout=30.0)
            job = json.loads(raw.decode("utf-8"))

        if abort_flag.is_set():
            self._delete_best_effort(job_id)
            raise RequestAborted(f"aborted before downloading upstream video {job_id}")
        _, mp4_bytes = self._request(
            "GET", f"/v1/videos/{urllib.parse.quote(job_id)}/content", timeout=120.0)
        if not is_valid_mp4_header(mp4_bytes):
            raise RuntimeError("upstream video content is not a valid MP4 (missing ftyp box)")
        if len(mp4_bytes) > MAX_VIDEO_ARTIFACT_BYTES:
            raise RuntimeError(
                f"upstream MP4 ({len(mp4_bytes)} bytes) exceeds {MAX_VIDEO_ARTIFACT_BYTES} byte limit")
        elapsed_s = time.perf_counter() - started
        return VideoGenerationResult(
            mp4_bytes=mp4_bytes,
            width=req.width,
            height=req.height,
            fps=req.fps,
            frames=req.num_frames,
            seconds=float(req.seconds),
            model=self.model,
            revision=self.revision,
            elapsed_s=elapsed_s,
        )


class VideoStage(ExternalStageServer):
    """Persistent single-request video stage speaking ummInfer ZMQ/msgpack."""

    def __init__(self, name, recv_endpoint, coordinator_endpoint, abort_endpoint,
                 backend, default_width=704, default_height=480,
                 default_seconds=2, max_seconds=6, default_fps=16,
                 max_frames=81, default_steps=20, max_steps=50,
                 default_guidance=5.0, perf_log=None):
        super().__init__(
            name, recv_endpoint, coordinator_endpoint, abort_endpoint,
            backend=backend, perf_log=perf_log)
        self.default_width = int(default_width)
        self.default_height = int(default_height)
        self.default_seconds = int(default_seconds)
        self.max_seconds = int(max_seconds)
        self.default_fps = int(default_fps)
        self.max_frames = int(max_frames)
        self.default_steps = int(default_steps)
        self.max_steps = int(max_steps)
        self.default_guidance = float(default_guidance)

    def _ready_line(self):
        return (
            f"ready kind=video name={self.name} "
            f"model={getattr(self.backend, 'model_id', getattr(self.backend, 'model', 'UNKNOWN'))} "
            f"revision={getattr(self.backend, 'revision', 'UNKNOWN')}")

    def parse_request(self, message) -> VideoRequest:
        data = message.get("data")
        if not isinstance(data, dict):
            raise ValueError("video submit missing data map")
        request = data.get("request")
        if not isinstance(request, dict):
            raise ValueError("video submit missing request map")
        inputs = request.get("inputs")
        if not isinstance(inputs, dict):
            raise ValueError("video submit missing inputs map")
        prompt = inputs.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("video.prompt must be a non-empty string")

        output_format = inputs.get("output_format", "mp4")
        if not isinstance(output_format, str) or output_format != "mp4":
            raise ValueError("video.output_format must be mp4")

        align = getattr(self.backend, "spatial_align", 32)
        width, height = parse_size(
            inputs.get("size"), self.default_width, self.default_height,
            align=align, min_dim=128, max_dim=1280)

        seconds = inputs.get("seconds", self.default_seconds)
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds < 1:
            raise ValueError("video.seconds must be a positive integer")
        if seconds > self.max_seconds:
            raise ValueError(f"video.seconds {seconds} exceeds max {self.max_seconds}")

        fps = inputs.get("fps", self.default_fps)
        if isinstance(fps, bool) or not isinstance(fps, int) or not (1 <= fps <= 60):
            raise ValueError("video.fps must be an integer in [1, 60]")

        temporal_stride = getattr(self.backend, "temporal_stride", 4)
        if "num_frames" in inputs and inputs["num_frames"] is not None:
            num_frames = inputs["num_frames"]
            if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
                raise ValueError("video.num_frames must be a positive integer")
            if num_frames > self.max_frames:
                raise ValueError(f"video.num_frames {num_frames} exceeds max {self.max_frames}")
            if temporal_stride > 1 and (num_frames - 1) % temporal_stride != 0:
                raise ValueError(
                    f"video.num_frames {num_frames} must satisfy (n - 1) % {temporal_stride} == 0")
        else:
            num_frames = align_frame_count(
                seconds, fps, self.max_frames, temporal_stride=temporal_stride)

        steps = inputs.get("steps", inputs.get("num_inference_steps", self.default_steps))
        if isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= self.max_steps):
            raise ValueError(f"video.steps must be an integer in [1, {self.max_steps}]")

        guidance = inputs.get("guidance_scale", self.default_guidance)
        if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not math.isfinite(guidance):
            raise ValueError("video.guidance_scale must be a finite number")

        seed = inputs.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("video.seed must be an integer")

        negative_prompt = inputs.get("negative_prompt", "")
        if not isinstance(negative_prompt, str):
            raise ValueError("video.negative_prompt must be a string")

        image_input = inputs.get("image")
        init_image_bytes = None
        if image_input is not None:
            if isinstance(image_input, bytes):
                init_image_bytes = image_input
            elif isinstance(image_input, str):
                if not image_input.startswith("data:image/") or "," not in image_input:
                    raise ValueError("video.image must be binary bytes or an image data URL")
                header, encoded = image_input.split(",", 1)
                if ";base64" not in header:
                    raise ValueError("video.image data URL must use base64")
                try:
                    init_image_bytes = base64.b64decode(encoded, validate=True)
                except (ValueError, base64.binascii.Error) as exc:
                    raise ValueError("video.image has invalid base64") from exc
            else:
                raise ValueError("video.image must be binary bytes or an image data URL")
            if not init_image_bytes or len(init_image_bytes) > 16 * 1024 * 1024:
                raise ValueError("video.image must be non-empty and at most 16 MiB")
        if inputs.get("anchor_explicit", False) and init_image_bytes is None:
            raise ValueError("explicit I2V anchor requires video.image bytes")
        anchor_sha256 = inputs.get("anchor_sha256")
        if anchor_sha256 is not None:
            if init_image_bytes is None or not isinstance(anchor_sha256, str) \
                    or hashlib.sha256(init_image_bytes).hexdigest() != anchor_sha256:
                raise ValueError("video.image does not match anchor_sha256")

        return VideoRequest(
            prompt=prompt.strip(),
            width=width,
            height=height,
            seconds=seconds,
            fps=fps,
            num_frames=num_frames,
            steps=steps,
            guidance_scale=float(guidance),
            seed=seed,
            negative_prompt=negative_prompt,
            output_format=output_format,
            init_image_bytes=init_image_bytes,
        )

    def complete_artifact(self, request_id, res: VideoGenerationResult):
        return {
            "type": "complete",
            "request_id": request_id,
            "from_stage": self.name,
            "success": True,
            "result": {
                "media_type": "video",
                "mime_type": "video/mp4",
                "format": "mp4",
                "data": res.mp4_bytes,
                "size": f"{res.width}x{res.height}",
                "width": res.width,
                "height": res.height,
                "fps": res.fps,
                "frames": res.frames,
                "seconds": res.seconds,
                "model": res.model,
                "revision": res.revision,
            },
            "error": None,
        }

    def process(self, message, abort_flag: threading.Event):
        request_id = message.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            print("video stage discarded submit without a request id", file=sys.stderr)
            return
        if abort_flag.is_set() or not self.running:
            return
        try:
            req = self.parse_request(message)
            self.write_perf({
                "event": "request_start",
                "request_id": request_id,
                "width": req.width,
                "height": req.height,
                "fps": req.fps,
                "num_frames": req.num_frames,
                "steps": req.steps,
                "seed": req.seed,
            })
            res = self.backend.generate(req, abort_flag)
            if abort_flag.is_set() or not self.running:
                return
            self.write_perf({
                "event": "request",
                "request_id": request_id,
                "bytes": len(res.mp4_bytes),
                "width": res.width,
                "height": res.height,
                "fps": res.fps,
                "frames": res.frames,
                "seconds": res.seconds,
                "elapsed_s": round(res.elapsed_s, 3),
                "model": res.model,
                "revision": res.revision,
            })
            print(
                f"video request request_id={request_id} status=ok "
                f"bytes={len(res.mp4_bytes)} size={res.width}x{res.height} "
                f"frames={res.frames} fps={res.fps} elapsed_s={res.elapsed_s:.2f}",
                file=sys.stderr, flush=True,
            )
            self.emit(self.complete_artifact(request_id, res))
        except RequestAborted as exc:
            self.write_perf({
                "event": "aborted",
                "request_id": request_id,
                "reason": str(exc),
            })
            print(
                f"video request request_id={request_id} status=aborted reason={exc}",
                file=sys.stderr, flush=True,
            )
            return
        except Exception as exc:
            if abort_flag.is_set() or not self.running:
                return
            error = str(exc) or type(exc).__name__
            self.write_perf({
                "event": "error",
                "request_id": request_id,
                "error": error,
            })
            print(
                f"video request request_id={request_id} status=error error={error}",
                file=sys.stderr, flush=True,
            )
            self.emit(self.complete_error(request_id, error))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="video")
    parser.add_argument("--recv", required=True)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--abort", required=True)
    parser.add_argument("--backend", choices=("diffusers", "upstream"), default="diffusers")
    parser.add_argument("--model", default="", help="Local Diffusers model directory (diffusers backend)")
    parser.add_argument("--model-id", default="", help="Human-readable model identifier for metadata")
    parser.add_argument("--revision", default="", help="Pinned model revision SHA (defaults to auto-detect or UNKNOWN)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--upstream-base-url", default="")
    parser.add_argument("--upstream-model", default="")
    parser.add_argument("--upstream-api-key", default="")
    parser.add_argument("--default-width", type=int, default=704)
    parser.add_argument("--default-height", type=int, default=480)
    parser.add_argument("--default-seconds", type=int, default=2)
    parser.add_argument("--max-seconds", type=int, default=6)
    parser.add_argument("--default-fps", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=81)
    parser.add_argument("--default-steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--default-guidance", type=float, default=5.0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--perf-log", default=None)
    args = parser.parse_args(argv)

    if args.backend == "diffusers":
        if not args.model:
            parser.error("--model is required for --backend diffusers")
        backend = DiffusersVideoBackend(
            model_path=args.model,
            gpu=args.gpu,
            model_id=args.model_id or None,
            revision=args.revision or None,
            ffmpeg_bin=args.ffmpeg,
        )
    else:
        if not args.upstream_base_url or not args.upstream_model:
            parser.error("--upstream-base-url and --upstream-model are required for --backend upstream")
        backend = UpstreamVideoBackend(
            base_url=args.upstream_base_url,
            model=args.upstream_model,
            api_key=args.upstream_api_key,
            revision=args.revision or None,
        )

    stage = VideoStage(
        name=args.name,
        recv_endpoint=args.recv,
        coordinator_endpoint=args.coordinator,
        abort_endpoint=args.abort,
        backend=backend,
        default_width=args.default_width,
        default_height=args.default_height,
        default_seconds=args.default_seconds,
        max_seconds=args.max_seconds,
        default_fps=args.default_fps,
        max_frames=args.max_frames,
        default_steps=args.default_steps,
        max_steps=args.max_steps,
        default_guidance=args.default_guidance,
        perf_log=args.perf_log,
    )
    stage.serve()


if __name__ == "__main__":
    main()
