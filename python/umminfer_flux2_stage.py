#!/usr/bin/env python3
"""Replaceable FLUX.2-klein image stage for the ummInfer UnifiedEngine.

Speaks the native ZeroMQ + MessagePack stage protocol (`stage_ready`, `submit`,
`abort`, `shutdown`, `complete`) so a local Diffusers FLUX.2-klein checkpoint
plugs into `umm-infer serve --image-entry image --image-entry-endpoint
ipc://...` without changing the C++ control plane.

Supports text-to-image (`inputs.prompt`) and image editing (`inputs.image`,
a base64 data URL or exact MessagePack binary) through the same
`Flux2KleinPipeline`. Explicit narrative references additionally bind the binary
source to `anchor_slot_index` and a verified `anchor_sha256` before generation.

The transport, cancellation and heartbeat machinery lives in
:mod:`umminfer_stage_runtime`; this module keeps only the FLUX.2 request
contract and its two backends.
"""

import argparse
import hashlib
import io
import math
from pathlib import Path
import random
import sys
import threading
import time

# Loaded by importlib from an explicit path under ``python -I`` (the script
# directory is absent from sys.path); make sibling modules importable.
_PYTHON_DIR = str(Path(__file__).resolve().parent)
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from umminfer_stage_runtime import (
    ABORT_TOMBSTONE_TTL_S,
    MAX_IMAGE_ARTIFACT_BYTES,
    MAX_INPUT_IMAGE_BYTES,
    READY_HEARTBEAT_S,
    PNG_SIGNATURE,
    ExternalStageServer,
    RequestAborted,
    decode_data_url,
    decode_image_input,
    detect_model_revision,
    encode_png,
    is_valid_png,
    pack_message,
    parse_size,
    png_dimensions,
    unpack_message,
)

from dataclasses import dataclass


@dataclass(frozen=True)
class Flux2Request:
    prompt: str
    width: int
    height: int
    steps: int
    guidance_scale: float
    seed: int | None
    image_bytes: bytes | None = None


@dataclass(frozen=True)
class Flux2Result:
    png_bytes: bytes
    width: int
    height: int
    steps: int
    seed: int
    model: str
    revision: str
    backend: str
    elapsed_s: float
    denoise_ms: float


class MockFlux2Backend:
    """Deterministic offline backend: a valid PNG, no torch, no GPU."""

    model_id = "flux2-klein-4b-mock"
    revision = "UNKNOWN"
    backend_name = "mock"
    align = 16

    def __init__(self):
        self.model_id = "flux2-klein-4b-mock"

    def load(self):
        return

    def generate(self, req: Flux2Request, abort_flag: threading.Event):
        import zlib
        started = time.perf_counter()
        seed = req.seed if req.seed is not None else random.randrange(2**31)
        width, height = req.width, req.height
        # A cheap gradient that depends on the prompt, seed and edit input so
        # determinism and image-to-image difference checks are meaningful.
        digest = zlib.crc32(req.prompt.encode("utf-8")) ^ (seed & 0xFFFFFFFF)
        if req.image_bytes:
            digest ^= zlib.crc32(req.image_bytes)
        rows = []
        for y in range(height):
            if abort_flag.is_set():
                raise RequestAborted("aborted during mock generation")
            base = (y * 255) // max(1, height - 1)
            row = bytearray()
            for x in range(width):
                row += bytes((
                    (base + (digest & 0xFF)) & 0xFF,
                    (base + ((digest >> 8) & 0xFF)) & 0xFF,
                    (base + (x * 255 // max(1, width - 1))) & 0xFF,
                ))
            rows.append(bytes(row))
        png = encode_png(width, height, b"".join(rows))
        return Flux2Result(
            png_bytes=png, width=width, height=height, steps=req.steps,
            seed=seed, model=self.model_id, revision=self.revision,
            backend=self.backend_name,
            elapsed_s=time.perf_counter() - started, denoise_ms=0.0)


class DiffusersFlux2Backend:
    """Real local Diffusers FLUX.2-klein backend (text-to-image and edit)."""

    backend_name = "diffusers"

    def __init__(self, model_path, gpu=0, model_id=None, revision=None,
                 align=16):
        self.model_path = str(model_path)
        self.gpu = int(gpu)
        self.model_id = model_id or Path(self.model_path).name
        self.revision = detect_model_revision(self.model_path, revision)
        self.align = int(align)
        self.pipe = None
        self.device = None
        self._accepts_guidance = True

    def load(self):
        if self.pipe is not None:
            return
        import torch
        import diffusers

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for diffusers flux2 backend")
        if self.gpu < 0 or self.gpu >= torch.cuda.device_count():
            raise RuntimeError(
                f"requested --gpu {self.gpu} out of range "
                f"(device_count={torch.cuda.device_count()})")
        self.device = torch.device(f"cuda:{self.gpu}")
        torch.cuda.set_device(self.device)

        cls = getattr(diffusers, "Flux2KleinPipeline", None)
        if cls is None:
            cls = getattr(diffusers, "Flux2Pipeline", None)
        if cls is not None:
            self.pipe = cls.from_pretrained(
                self.model_path, torch_dtype=torch.bfloat16)
        else:
            self.pipe = diffusers.DiffusionPipeline.from_pretrained(
                self.model_path, torch_dtype=torch.bfloat16)

        try:
            import inspect
            params = inspect.signature(self.pipe.__call__).parameters
            self._accepts_guidance = "guidance_scale" in params
        except (TypeError, ValueError):
            self._accepts_guidance = True

        self.pipe.to(self.device)
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)

    def _prepare_image(self, raw: bytes):
        from PIL import Image

        image = Image.open(io.BytesIO(raw)).convert("RGB")
        width = max(self.align, (image.width // self.align) * self.align)
        height = max(self.align, (image.height // self.align) * self.align)
        if (width, height) != image.size:
            image = image.resize((width, height), Image.LANCZOS)
        return image, width, height

    def generate(self, req: Flux2Request, abort_flag: threading.Event):
        import torch

        if abort_flag.is_set():
            raise RequestAborted("aborted before diffusion started")

        started = time.perf_counter()
        seed = req.seed if req.seed is not None else random.randrange(2**31)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        state = {"last_step": 0}

        def on_step_end(pipe, step_index, timestep, callback_kwargs):
            state["last_step"] = int(step_index) + 1
            if abort_flag.is_set():
                if hasattr(pipe, "_interrupt"):
                    pipe._interrupt = True
                raise RequestAborted(
                    f"aborted at denoising step {step_index + 1}/{req.steps}")
            return callback_kwargs

        width, height = req.width, req.height
        kwargs = {
            "prompt": req.prompt,
            "num_inference_steps": req.steps,
            "generator": generator,
            "callback_on_step_end": on_step_end,
        }
        if self._accepts_guidance:
            kwargs["guidance_scale"] = float(req.guidance_scale)
        if req.image_bytes is not None:
            image, width, height = self._prepare_image(req.image_bytes)
            kwargs["image"] = image
        else:
            kwargs["width"] = width
            kwargs["height"] = height

        denoise_started = time.perf_counter()
        try:
            with torch.inference_mode():
                output = self.pipe(**kwargs)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        denoise_ms = (time.perf_counter() - denoise_started) * 1000.0
        if abort_flag.is_set():
            raise RequestAborted("aborted after diffusion completed")

        images = getattr(output, "images", None)
        if not images:
            raise RuntimeError("flux2 pipeline returned no images")
        image = images[0]
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        png = buffer.getvalue()
        actual_w, actual_h = image.size
        if not is_valid_png(png):
            raise RuntimeError("flux2 pipeline produced invalid PNG bytes")
        if len(png) > MAX_IMAGE_ARTIFACT_BYTES:
            raise RuntimeError(
                f"encoded PNG ({len(png)} bytes) exceeds "
                f"{MAX_IMAGE_ARTIFACT_BYTES} byte limit")
        return Flux2Result(
            png_bytes=png, width=int(actual_w), height=int(actual_h),
            steps=req.steps, seed=int(seed), model=self.model_id,
            revision=self.revision, backend=self.backend_name,
            elapsed_s=time.perf_counter() - started, denoise_ms=denoise_ms)


class Flux2Stage(ExternalStageServer):
    """Persistent single-request image stage speaking ummInfer ZMQ/msgpack."""

    def __init__(self, name, recv_endpoint, coordinator_endpoint, abort_endpoint,
                 backend, default_width=1024, default_height=1024,
                 default_steps=4, max_steps=50, default_guidance=4.0,
                 perf_log=None):
        super().__init__(
            name, recv_endpoint, coordinator_endpoint, abort_endpoint,
            backend=backend, perf_log=perf_log)
        self.default_width = int(default_width)
        self.default_height = int(default_height)
        self.default_steps = int(default_steps)
        self.max_steps = int(max_steps)
        self.default_guidance = float(default_guidance)

    def _ready_line(self):
        return (
            f"ready kind=image name={self.name} "
            f"model={getattr(self.backend, 'model_id', 'UNKNOWN')} "
            f"revision={getattr(self.backend, 'revision', 'UNKNOWN')}")

    def parse_request(self, message) -> Flux2Request:
        data = message.get("data")
        if not isinstance(data, dict):
            raise ValueError("image submit missing data map")
        request = data.get("request")
        if not isinstance(request, dict):
            raise ValueError("image submit missing request map")
        inputs = request.get("inputs")
        if not isinstance(inputs, dict):
            raise ValueError("image submit missing inputs map")
        prompt = inputs.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("image.prompt must be a non-empty string")

        output_format = inputs.get("output_format", "png")
        if not isinstance(output_format, str) or output_format != "png":
            raise ValueError("image.output_format must be png")

        align = getattr(self.backend, "align", 16)
        width, height = parse_size(
            inputs.get("size"), self.default_width, self.default_height,
            align=align)

        steps = inputs.get("steps", inputs.get("num_inference_steps",
                                              self.default_steps))
        if isinstance(steps, bool) or not isinstance(steps, int) \
                or not (1 <= steps <= self.max_steps):
            raise ValueError(f"image.steps must be an integer in [1, {self.max_steps}]")

        guidance = inputs.get("guidance_scale", inputs.get("guidance",
                                                          self.default_guidance))
        if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) \
                or not math.isfinite(guidance) or guidance < 0:
            raise ValueError("image.guidance_scale must be a finite non-negative number")

        seed = inputs.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("image.seed must be an integer")
        if seed is not None and seed < 0:
            raise ValueError("image.seed must be a non-negative integer")

        image_bytes = None
        if inputs.get("image") is not None:
            image_bytes = decode_image_input(inputs["image"])

        if "anchor_crop" in inputs:
            raise ValueError("anchor_crop is only valid for native video I2V")
        explicit = inputs.get("anchor_explicit", False)
        if not isinstance(explicit, bool):
            raise ValueError("image.anchor_explicit must be boolean")
        has_anchor_metadata = any(
            key in inputs for key in ("anchor_slot_index", "anchor_sha256"))
        if has_anchor_metadata and not explicit:
            raise ValueError("image anchor metadata requires anchor_explicit=true")
        if explicit:
            if image_bytes is None:
                raise ValueError("explicit image reference requires image bytes")
            anchor_index = inputs.get("anchor_slot_index")
            if isinstance(anchor_index, bool) or not isinstance(anchor_index, int) \
                    or anchor_index < 0:
                raise ValueError("image.anchor_slot_index must be a non-negative integer")
            declared = inputs.get("anchor_sha256")
            actual = hashlib.sha256(image_bytes).hexdigest()
            if not isinstance(declared, str) or declared != actual:
                raise ValueError("image does not match anchor_sha256")

        return Flux2Request(
            prompt=prompt.strip(), width=width, height=height, steps=steps,
            guidance_scale=float(guidance), seed=seed, image_bytes=image_bytes)

    def complete_artifact(self, request_id, res: Flux2Result):
        return {
            "type": "complete",
            "request_id": request_id,
            "from_stage": self.name,
            "success": True,
            "result": {
                "media_type": "image",
                "mime_type": "image/png",
                "format": "png",
                "size": f"{res.width}x{res.height}",
                "width": res.width,
                "height": res.height,
                "seed": res.seed,
                "steps": res.steps,
                "denoise_ms": round(res.denoise_ms, 3),
                "model": res.model,
                "revision": res.revision,
                "backend": res.backend,
                "data": res.png_bytes,
            },
            "error": None,
        }

    def process(self, message, abort_flag: threading.Event):
        request_id = message.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            print("image stage discarded submit without a request id",
                  file=sys.stderr)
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
                "steps": req.steps,
                "seed": req.seed,
                "edit": req.image_bytes is not None,
            })
            res = self.backend.generate(req, abort_flag)
            if abort_flag.is_set() or not self.running:
                return
            self.write_perf({
                "event": "request",
                "request_id": request_id,
                "bytes": len(res.png_bytes),
                "width": res.width,
                "height": res.height,
                "steps": res.steps,
                "seed": res.seed,
                "denoise_ms": round(res.denoise_ms, 3),
                "elapsed_s": round(res.elapsed_s, 3),
                "model": res.model,
                "revision": res.revision,
                "backend": res.backend,
            })
            print(
                f"image request request_id={request_id} status=ok "
                f"bytes={len(res.png_bytes)} size={res.width}x{res.height} "
                f"steps={res.steps} seed={res.seed} "
                f"elapsed_s={res.elapsed_s:.2f}",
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
                f"image request request_id={request_id} status=aborted reason={exc}",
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
                f"image request request_id={request_id} status=error error={error}",
                file=sys.stderr, flush=True,
            )
            self.emit(self.complete_error(request_id, error))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="image")
    parser.add_argument("--recv", "--recv-endpoint", dest="recv", required=True)
    parser.add_argument("--coordinator", "--coordinator-endpoint",
                        dest="coordinator", required=True)
    parser.add_argument("--abort", "--abort-endpoint", dest="abort", required=True)
    parser.add_argument("--backend", choices=("diffusers", "mock"), default="diffusers")
    parser.add_argument("--model", default="", help="Local Diffusers model directory")
    parser.add_argument("--model-id", default="",
                        help="Human-readable model identifier for metadata")
    parser.add_argument("--revision", default="",
                        help="Pinned model revision SHA (defaults to auto-detect or UNKNOWN)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--default-size", default="1024x1024")
    parser.add_argument("--default-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--default-guidance", type=float, default=4.0)
    parser.add_argument("--perf-log", default=None)
    args = parser.parse_args(argv)

    if args.backend == "diffusers":
        if not args.model:
            parser.error("--model is required for --backend diffusers")
        backend = DiffusersFlux2Backend(
            model_path=args.model, gpu=args.gpu,
            model_id=args.model_id or None, revision=args.revision or None)
    else:
        backend = MockFlux2Backend()
        if args.model_id:
            backend.model_id = args.model_id

    align = getattr(backend, "align", 16)
    default_width, default_height = parse_size(
        args.default_size, 1024, 1024, align=align)

    stage = Flux2Stage(
        name=args.name,
        recv_endpoint=args.recv,
        coordinator_endpoint=args.coordinator,
        abort_endpoint=args.abort,
        backend=backend,
        default_width=default_width,
        default_height=default_height,
        default_steps=args.default_steps,
        max_steps=args.max_steps,
        default_guidance=args.default_guidance,
        perf_log=args.perf_log,
    )
    stage.serve()


if __name__ == "__main__":
    main()
