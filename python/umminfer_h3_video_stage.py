#!/usr/bin/env python3
"""Optional MiniMax-H3 joint video/audio external stage for ummInfer.

This process speaks the existing ZeroMQ + MessagePack external-stage protocol.
It is deliberately separate from the native Wan2.2-TI2V-5B stage: a deployment
selects it with its normal video-entry/stage configuration, never a client-side
backend switch. Only an explicitly supplied local Diffusers model directory is
accepted; pipeline and component loading always use local_files_only=True.

Real model execution is not exercised by the offline contract tests. The tests
use stub pipelines and CPU-generated media to validate the process contract and
FFmpeg muxing without downloading weights or touching an accelerator.
"""

import argparse
import base64
import binascii
from dataclasses import dataclass
import hashlib
import hmac
import importlib.util
import io
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave


def _load_video_stage_contract():
    """Load the accepted sibling contract, including under ``python -I``."""
    path = Path(__file__).resolve().with_name("umminfer_video_stage.py")
    spec = importlib.util.spec_from_file_location("umminfer_video_stage", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load external video stage contract from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_VIDEO = _load_video_stage_contract()
VideoStageContract = _VIDEO.VideoStage
RequestAborted = _VIDEO.RequestAborted
MAX_VIDEO_ARTIFACT_BYTES = _VIDEO.MAX_VIDEO_ARTIFACT_BYTES
pack_message = _VIDEO.pack_message
unpack_message = _VIDEO.unpack_message
detect_model_revision = _VIDEO.detect_model_revision
is_valid_mp4_header = _VIDEO.is_valid_mp4_header

H3_FPS = 24
H3_AUDIO_SAMPLE_RATE = 32000
H3_AUDIO_CHANNELS = 2
H3_MIN_FRAMES = 124
H3_MAX_FRAMES = 345  # 17*20+5; 362 frames would exceed the 15 s model limit.
H3_DEFAULT_FRAMES = 124
H3_MAX_INPUT_IMAGE_BYTES = 16 * 1024 * 1024
H3_AUDIO_DURATION_TOLERANCE_S = 1.0 / 40.0  # one native audio-latent tick
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class H3VideoRequest:
    prompt: str
    width: int | None
    height: int | None
    seconds: int
    fps: int
    num_frames: int
    steps: int
    seed: int
    output_format: str
    init_image_bytes: bytes | None = None
    last_image_bytes: bytes | None = None
    anchor_sha256: str | None = None
    last_image_sha256: str | None = None

    @property
    def conditioning(self):
        if self.init_image_bytes is not None and self.last_image_bytes is not None:
            return "fl2va-first-last"
        if self.init_image_bytes is not None:
            return "fl2va-first"
        if self.last_image_bytes is not None:
            return "fl2va-last"
        return "t2va"


@dataclass(frozen=True)
class H3VideoResult:
    mp4_bytes: bytes
    width: int
    height: int
    fps: int
    frames: int
    seconds: float
    model: str
    revision: str
    elapsed_s: float
    seed: int
    steps: int
    conditioning: str
    audio_sample_rate: int
    audio_channels: int
    audio_samples: int
    audio_seconds: float
    video_time_base: str
    video_pts_step: int
    anchor_sha256: str | None = None
    last_image_sha256: str | None = None


def align_h3_num_frames(num_frames):
    """Round up to H3's ``17*n+5`` grid, rejecting the 5–15 s envelope."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 1:
        raise ValueError("video.num_frames must be a positive integer")
    aligned = ((num_frames - 5 + 16) // 17) * 17 + 5
    if aligned < H3_MIN_FRAMES or aligned > H3_MAX_FRAMES:
        raise ValueError(
            f"video.num_frames {num_frames} aligns to {aligned}, outside "
            f"[{H3_MIN_FRAMES}, {H3_MAX_FRAMES}] for 24 fps / 5–15 seconds")
    return aligned


def parse_h3_size(size_str, default_width=1344, default_height=768):
    """Parse a 32-aligned H3 canvas without resizing or changing its ratio."""
    if size_str is None:
        return default_width, default_height
    if not isinstance(size_str, str):
        raise ValueError("video.size must be formatted as WIDTHxHEIGHT")
    parts = size_str.lower().split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError("video.size must contain positive integers WIDTHxHEIGHT")
    width, height = int(parts[0]), int(parts[1])
    if width < 32 or height < 32 or width > 2048 or height > 2048:
        raise ValueError(f"video.size {width}x{height} is outside [32, 2048]")
    if width % 32 or height % 32:
        raise ValueError(f"video.size {width}x{height} must be divisible by 32")
    ratio = width / float(height)
    if ratio < 0.25 or ratio > 4.0:
        raise ValueError("video.size aspect ratio must be between 1:4 and 4:1")
    return width, height


def _decode_keyframe(value, field):
    """Return exact PNG/JPEG bytes; never fetch a path or remote URL."""
    if isinstance(value, str):
        if not value.startswith("data:") or "," not in value:
            raise ValueError(
                f"video.{field} must be MessagePack binary or an image base64 data URL")
        header, encoded = value.split(",", 1)
        media_type = header[5:].split(";", 1)[0].lower()
        if media_type not in ("image/png", "image/jpeg", "image/jpg"):
            raise ValueError(f"video.{field} data URL must contain PNG or JPEG image media")
        if ";base64" not in header.lower():
            raise ValueError(f"video.{field} data URL must use base64")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError(f"video.{field} has invalid base64") from exc
    elif isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    else:
        raise ValueError(
            f"video.{field} must be MessagePack binary or an image base64 data URL")
    if not raw or len(raw) > H3_MAX_INPUT_IMAGE_BYTES:
        raise ValueError(
            f"video.{field} must be non-empty and at most {H3_MAX_INPUT_IMAGE_BYTES} bytes")
    if not (raw.startswith(PNG_SIGNATURE) or raw.startswith(b"\xff\xd8\xff")):
        raise ValueError(f"video.{field} is not PNG or JPEG image bytes")
    return raw


def _validated_digest(raw, value, field):
    if value is None:
        return None
    if raw is None:
        raise ValueError(f"video.{field} requires its corresponding image bytes")
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"video.{field} must be a 64-character SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"video.{field} must be a SHA-256 hex digest") from exc
    actual = hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(actual, value.lower()):
        raise ValueError(f"video.{field} does not match the exact image bytes")
    return actual


def resolve_local_model_root(model_path):
    """Validate an explicit offline H3 root and its modular model index."""
    if not isinstance(model_path, (str, os.PathLike)) or not str(model_path).strip():
        raise ValueError("H3 backend requires an explicit local --model directory")
    text = str(model_path)
    if "://" in text:
        raise ValueError("H3 --model must be a local directory, not a URL or repository id")
    root = Path(text).expanduser()
    if not root.is_dir():
        raise ValueError(f"H3 local model directory does not exist: {root}")
    root = root.resolve(strict=True)
    index = root / "modular_model_index.json"
    if not index.is_file():
        raise ValueError(f"H3 local model root is missing modular_model_index.json: {root}")
    try:
        config = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"H3 modular_model_index.json is unreadable: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("H3 modular_model_index.json must contain a JSON object")
    return root


def _as_numpy(value):
    """Detach a Torch-like tensor or pass an array through without mutation."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return value


def _unpack_media_output(results):
    """Return ``(videos, audio, sampling_rate)`` from every supported shape.

    Real Diffusers 0.43 ``MiniMaxH3ModularPipeline(output=("videos", "audio",
    "sampling_rate"))`` returns a dict keyed by those names; the audio block
    declares the singular ``audio`` key (the plural ``audios`` spelling from
    older examples is accepted as an alias). Contract stubs may return a
    positional tuple or a SimpleNamespace.
    """
    if isinstance(results, dict):
        audio = results.get("audio")
        if audio is None:
            audio = results.get("audios")
        return results.get("videos"), audio, results.get("sampling_rate")
    if isinstance(results, (list, tuple)):
        videos = results[0] if len(results) > 0 else None
        audio = results[1] if len(results) > 1 else None
        rate = results[2] if len(results) > 2 else None
        return videos, audio, rate
    videos = getattr(results, "videos", None)
    audio = getattr(results, "audio", None)
    if audio is None:
        audio = getattr(results, "audios", None)
    return videos, audio, getattr(results, "sampling_rate", None)


def _normalise_media_output(results, expected_frames):
    """Validate native H3 outputs before any lossy container encoding."""
    import numpy as np

    videos_raw, audio_raw, sampling_rate = _unpack_media_output(results)
    if videos_raw is None:
        raise RuntimeError("H3 pipeline did not return the requested video output")

    # Diffusers 0.43 VideoProcessor.postprocess_video stacks the batch for
    # output_type="np" and returns a 5D ndarray (B, F, H, W, 3); the "pil"
    # path returns [[PIL frames...]]; stubs may wrap a 4D array in a one-item
    # list or return a bare 4D array. Reduce every spelling to (F, H, W, 3).
    videos = _as_numpy(videos_raw) if hasattr(videos_raw, "detach") else videos_raw
    if isinstance(videos, np.ndarray):
        if videos.ndim == 5:
            if videos.shape[0] != 1:
                raise RuntimeError(
                    f"H3 pipeline must return exactly one video, got batch {videos.shape[0]}")
            frames = np.asarray(videos[0])
        elif videos.ndim == 4:
            frames = np.asarray(videos)
        else:
            raise RuntimeError(
                f"H3 video must have shape (frames, height, width, 3), got {videos.shape}")
    elif isinstance(videos, (list, tuple)):
        if len(videos) != 1:
            raise RuntimeError("H3 pipeline must return exactly one video")
        first = videos[0]
        first = _as_numpy(first) if hasattr(first, "detach") else first
        if isinstance(first, np.ndarray) and first.ndim == 5:
            if first.shape[0] != 1:
                raise RuntimeError("H3 pipeline must return exactly one video")
            frames = np.asarray(first[0])
        elif isinstance(first, np.ndarray) and first.ndim == 4:
            frames = np.asarray(first)
        elif isinstance(first, (list, tuple)):
            if not first:
                raise RuntimeError("H3 pipeline returned zero video frames")
            frames = np.stack([np.asarray(_as_numpy(frame)) for frame in first], axis=0)
        else:
            frames = np.asarray(_as_numpy(first))
    else:
        raise RuntimeError("H3 pipeline video output has an unsupported type")
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise RuntimeError(f"H3 video must have shape (frames, height, width, 3), got {frames.shape}")
    if int(frames.shape[0]) != int(expected_frames):
        raise RuntimeError(
            f"H3 video frame count {frames.shape[0]} != requested {expected_frames}")
    if frames.shape[1] < 32 or frames.shape[2] < 32 or frames.shape[1] % 32 or frames.shape[2] % 32:
        raise RuntimeError(f"H3 video canvas is not 32-aligned: {frames.shape}")
    if not np.isfinite(frames).all():
        raise RuntimeError("H3 video contains non-finite pixels")
    if frames.dtype != np.uint8:
        # Diffusers output_type=np is float RGB in [0,1]. Do not accept an
        # ambiguous [0,255] tensor and accidentally produce a dark video.
        if np.any(frames < 0.0) or np.any(frames > 1.0):
            raise RuntimeError("H3 float video pixels must be in [0,1]")
        frames = np.rint(frames * 255.0).astype(np.uint8)

    if isinstance(sampling_rate, bool) or not isinstance(sampling_rate, int) \
            or sampling_rate != H3_AUDIO_SAMPLE_RATE:
        raise RuntimeError("H3 pipeline sampling_rate must be native 32000 Hz")
    if isinstance(audio_raw, (list, tuple)):
        # Some output spellings wrap the single soundtrack in a one-item list.
        audio_raw = audio_raw[0] if audio_raw else None
    audio = np.asarray(_as_numpy(audio_raw))
    if audio.ndim == 3 and audio.shape[0] == 1:
        audio = audio[0]
    if audio.ndim != 2 or audio.shape[0] != H3_AUDIO_CHANNELS:
        raise RuntimeError(
            f"H3 audio must have shape (2, samples), got {audio.shape}")
    if audio.shape[1] == 0:
        raise RuntimeError("H3 pipeline returned an empty native soundtrack")
    if not np.issubdtype(audio.dtype, np.number) or not np.isfinite(audio).all():
        raise RuntimeError("H3 audio contains non-finite or non-numeric samples")
    audio = audio.astype(np.float32, copy=False)
    video_seconds = int(expected_frames) / float(H3_FPS)
    audio_seconds = int(audio.shape[1]) / float(H3_AUDIO_SAMPLE_RATE)
    if abs(audio_seconds - video_seconds) > H3_AUDIO_DURATION_TOLERANCE_S + 1e-9:
        raise RuntimeError(
            f"H3 audio/video duration mismatch: audio={audio_seconds:.6f}s "
            f"video={video_seconds:.6f}s")
    return frames, audio


def mux_h3_mp4(frames, audio, sampling_rate, abort_flag=None,
               ffmpeg_bin="ffmpeg", work_dir=None,
               max_bytes=MAX_VIDEO_ARTIFACT_BYTES):
    """Mux native H3 frames/audio without -shortest, padding, or truncation.

    Video uses an exact 1/24000 time base (1000 ticks per frame). Audio remains
    stereo 32 kHz and retains its full native sample count; AAC may add normal
    codec priming, but no stream is cut to the other stream's duration.
    """
    import numpy as np

    if sampling_rate != H3_AUDIO_SAMPLE_RATE:
        raise ValueError("H3 muxing requires native 32000 Hz audio")
    if len(frames) == 0:
        raise ValueError("H3 muxing requires at least one frame")
    first = np.asarray(frames[0])
    if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise ValueError("H3 muxing requires uint8 RGB frames")
    height, width = int(first.shape[0]), int(first.shape[1])
    audio = np.asarray(audio)
    if audio.ndim != 2 or audio.shape[0] != H3_AUDIO_CHANNELS or audio.shape[1] == 0:
        raise ValueError("H3 muxing requires non-empty stereo audio")
    if not np.isfinite(audio).all():
        raise ValueError("H3 muxing cannot encode non-finite audio")
    video_seconds = len(frames) / float(H3_FPS)
    audio_seconds = int(audio.shape[1]) / float(H3_AUDIO_SAMPLE_RATE)
    if abs(audio_seconds - video_seconds) > H3_AUDIO_DURATION_TOLERANCE_S + 1e-9:
        raise ValueError("H3 muxing refuses to truncate or pad a duration-mismatched soundtrack")

    # Match Diffusers' PCM16 ingestion scale while retaining every sample.
    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2", copy=False)
    with tempfile.TemporaryDirectory(prefix="umm-h3-mux-", dir=work_dir) as tmp:
        tmpdir = Path(tmp)
        audio_path = tmpdir / "native-32k-stereo.wav"
        output_path = tmpdir / "h3.mp4"
        with wave.open(str(audio_path), "wb") as wav:
            wav.setnchannels(H3_AUDIO_CHANNELS)
            wav.setsampwidth(2)
            wav.setframerate(H3_AUDIO_SAMPLE_RATE)
            wav.writeframes(np.ascontiguousarray(pcm.T).tobytes())

        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s:v", f"{width}x{height}", "-framerate", str(H3_FPS),
            "-i", "pipe:0", "-i", str(audio_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-video_track_timescale", "24000",
            "-c:a", "aac", "-b:a", "192k",
            "-ar", str(H3_AUDIO_SAMPLE_RATE), "-ac", str(H3_AUDIO_CHANNELS),
            "-movflags", "+faststart", "-f", "mp4", str(output_path),
        ]
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE)
        try:
            for index, frame in enumerate(frames):
                if abort_flag is not None and abort_flag.is_set():
                    raise RequestAborted("aborted during H3 MP4 video encoding")
                arr = np.asarray(frame)
                if arr.shape != (height, width, 3) or arr.dtype != np.uint8:
                    raise ValueError(f"H3 frame {index} changed shape or dtype during encoding")
                proc.stdin.write(arr.tobytes())
            proc.stdin.close()
            proc.stdin = None
            while proc.poll() is None:
                if abort_flag is not None and abort_flag.is_set():
                    raise RequestAborted("aborted while finalizing H3 MP4")
                time.sleep(0.01)
            stderr = proc.stderr.read().decode("utf-8", errors="replace").strip()
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg H3 mux failed (rc={proc.returncode}): {stderr}")
            if abort_flag is not None and abort_flag.is_set():
                raise RequestAborted("aborted after H3 MP4 encoding")
            mp4_bytes = output_path.read_bytes()
            if not is_valid_mp4_header(mp4_bytes):
                raise RuntimeError("ffmpeg H3 output has no valid MP4 ftyp box")
            if len(mp4_bytes) > max_bytes:
                raise RuntimeError(
                    f"encoded H3 MP4 ({len(mp4_bytes)} bytes) exceeds {max_bytes} byte limit")
            return mp4_bytes, width, height
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3)
            if proc.stderr is not None:
                proc.stderr.close()


class DiffusersH3Backend:
    """Offline MiniMaxH3ModularPipeline backend with component auto-offload."""

    spatial_align = 32
    temporal_stride = 17  # Request parsing uses align_h3_num_frames, not Wan 4k+1.
    backend_name = "diffusers-minimax-h3"

    def __init__(self, model_path, gpu=0, model_id=None, revision=None,
                 ffmpeg_bin="ffmpeg", memory_reserve_margin="12GB",
                 torch_module=None, diffusers_module=None):
        self.model_path = str(model_path)
        self.gpu = int(gpu)
        self.model_id = model_id or Path(self.model_path).name
        self.revision = detect_model_revision(self.model_path, revision)
        self.ffmpeg_bin = ffmpeg_bin
        self.memory_reserve_margin = memory_reserve_margin
        self.pipe = None
        self.manager = None
        self.device = None
        self._torch = torch_module
        self._diffusers = diffusers_module

    def load(self):
        if self.pipe is not None:
            return
        torch = self._torch
        diffusers = self._diffusers
        if torch is None:
            import torch as torch_module
            torch = torch_module
        if diffusers is None:
            import diffusers as diffusers_module
            diffusers = diffusers_module
        self._torch, self._diffusers = torch, diffusers

        root = resolve_local_model_root(self.model_path)
        self.model_path = str(root)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for the MiniMax-H3 external backend")
        if self.gpu < 0 or self.gpu >= torch.cuda.device_count():
            raise RuntimeError(
                f"requested --gpu {self.gpu} out of range (device_count={torch.cuda.device_count()})")
        self.device = torch.device(f"cuda:{self.gpu}")
        torch.cuda.set_device(self.device)

        # Defence in depth in addition to local_files_only on both loading
        # calls. This dedicated stage must never turn a missing local file into
        # a Hub request, even if a component index still names a remote repo.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["DIFFUSERS_OFFLINE"] = "1"

        pipeline_cls = getattr(diffusers, "MiniMaxH3ModularPipeline", None)
        manager_cls = getattr(diffusers, "ComponentsManager", None)
        if pipeline_cls is None or manager_cls is None:
            raise RuntimeError(
                "installed Diffusers lacks MiniMaxH3ModularPipeline/ComponentsManager")
        self.manager = manager_cls()
        self.pipe = pipeline_cls.from_pretrained(
            str(root), components_manager=self.manager,
            local_files_only=True, trust_remote_code=False)
        # Keep all t2va/fl2va call blocks, but load only the shared components
        # and transformer/ partition. This deliberately excludes ref2va's
        # transformer_ref/ weights. The scalar path override also replaces any
        # remote pretrained_model_name_or_path left in modular_model_index.json.
        self.pipe.load_components(
            workflow="t2va", dtype=torch.bfloat16,
            pretrained_model_name_or_path=str(root), local_files_only=True)
        self._require_loaded_components()
        self.manager.enable_auto_cpu_offload(
            device=self.device,
            memory_reserve_margin=self.memory_reserve_margin)
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)

    def _require_loaded_components(self):
        try:
            workflow = self.pipe.blocks.get_workflow("t2va")
            required = {
                spec.name for spec in workflow.expected_components
                if spec.default_creation_method == "from_pretrained"
            }
        except (AttributeError, TypeError):
            required = set()
        missing = [name for name in sorted(required) if getattr(self.pipe, name, None) is None]
        if missing:
            raise RuntimeError(
                "offline H3 component loading left required components unavailable: "
                + ", ".join(missing))

    @staticmethod
    def _walk_blocks(root, seen=None):
        if root is None:
            return
        if seen is None:
            seen = set()
        identity = id(root)
        if identity in seen:
            return
        seen.add(identity)
        yield root
        sub_blocks = getattr(root, "sub_blocks", None)
        children = list(sub_blocks.values()) if isinstance(sub_blocks, dict) else []
        for name in getattr(root, "block_names", ()):
            try:
                child = getattr(root, name)
            except AttributeError:
                continue
            if child not in children:
                children.append(child)
        for child in children:
            yield from DiffusersH3Backend._walk_blocks(child, seen)

    def _step_hooks(self, req, abort_flag, progress_callback):
        """Wrap H3's actual loop_step; this modular pipeline has no step callback."""
        patched = []
        completed = [0]
        # ModularPipeline.blocks returns a deepcopy; only _blocks is the live
        # execution graph. The public fallback keeps small contract stubs easy.
        root = getattr(self.pipe, "_blocks", None)
        if root is None:
            root = getattr(self.pipe, "blocks", None)
        for block in self._walk_blocks(root):
            cls_name = type(block).__name__
            if "Denoise" not in cls_name or not callable(getattr(block, "loop_step", None)):
                continue
            if any(block is entry[0] for entry in patched):
                continue
            had_own = "loop_step" in getattr(block, "__dict__", {})
            own = getattr(block, "__dict__", {}).get("loop_step")
            original = block.loop_step

            def checked_loop_step(*args, __original=original, **kwargs):
                if abort_flag.is_set():
                    raise RequestAborted(
                        f"aborted before H3 denoising step {completed[0] + 1}/{req.steps}")
                result = __original(*args, **kwargs)
                completed[0] += 1
                if progress_callback is not None:
                    progress_callback(completed[0], req.steps)
                if abort_flag.is_set():
                    raise RequestAborted(
                        f"aborted at H3 denoising step {completed[0]}/{req.steps}")
                return result

            block.loop_step = checked_loop_step
            patched.append((block, had_own, own))
        if not patched:
            raise RuntimeError("could not bind cooperative abort to an H3 denoising loop")
        return patched

    @staticmethod
    def _restore_step_hooks(patched):
        for block, had_own, own in reversed(patched):
            if had_own:
                block.loop_step = own
            else:
                delattr(block, "loop_step")

    @staticmethod
    def _decode_image(raw):
        from PIL import Image
        try:
            with Image.open(io.BytesIO(raw)) as source:
                source.load()
                if source.format not in ("PNG", "JPEG"):
                    raise ValueError(f"unsupported H3 keyframe format {source.format}")
                return source.convert("RGB")
        except Exception as exc:
            raise ValueError(f"H3 keyframe is not decodable PNG/JPEG: {exc}") from exc

    def generate(self, req: H3VideoRequest, abort_flag: threading.Event,
                 progress_callback=None) -> H3VideoResult:
        torch = self._torch
        if torch is None:
            import torch as torch_module
            torch = torch_module
            self._torch = torch
        if self.pipe is None:
            raise RuntimeError("H3 backend generate called before load")
        if abort_flag.is_set():
            raise RequestAborted("aborted before H3 diffusion started")
        started = time.perf_counter()
        generator = torch.Generator(device="cpu").manual_seed(int(req.seed))
        kwargs = {
            "prompt": req.prompt,
            "num_frames": req.num_frames,
            "num_inference_steps": req.steps,
            "generator": generator,
            "output_type": "np",
            # Diffusers 0.43's MiniMaxH3Blocks declares the audio output as
            # singular "audio" plus "sampling_rate"; the normaliser also
            # accepts the plural "audios" dict key and tuple/namespace stubs.
            "output": ("videos", "audio", "sampling_rate"),
        }
        # Omitting both lets H3 derive the canvas from the first keyframe. T2V
        # always has the explicit deployment default from request parsing.
        if req.width is not None:
            kwargs["width"], kwargs["height"] = req.width, req.height
        if req.init_image_bytes is not None:
            kwargs["image"] = self._decode_image(req.init_image_bytes)
        if req.last_image_bytes is not None:
            kwargs["last_image"] = self._decode_image(req.last_image_bytes)

        patched = self._step_hooks(req, abort_flag, progress_callback)
        try:
            with torch.inference_mode():
                results = self.pipe(**kwargs)
            if abort_flag.is_set():
                raise RequestAborted("aborted after H3 diffusion completed")
            frames, audio = _normalise_media_output(results, req.num_frames)
            actual_h, actual_w = int(frames.shape[1]), int(frames.shape[2])
            if req.width is not None and (actual_w, actual_h) != (req.width, req.height):
                raise RuntimeError(
                    f"H3 output canvas {actual_w}x{actual_h} != requested {req.width}x{req.height}")
            mp4_bytes, width, height = mux_h3_mp4(
                frames, audio, H3_AUDIO_SAMPLE_RATE, abort_flag=abort_flag,
                ffmpeg_bin=self.ffmpeg_bin)
            if abort_flag.is_set():
                raise RequestAborted("aborted after H3 MP4 muxing")
            return H3VideoResult(
                mp4_bytes=mp4_bytes, width=width, height=height,
                fps=H3_FPS, frames=len(frames),
                seconds=len(frames) / float(H3_FPS), model=self.model_id,
                revision=self.revision, elapsed_s=time.perf_counter() - started,
                seed=req.seed, steps=req.steps, conditioning=req.conditioning,
                audio_sample_rate=H3_AUDIO_SAMPLE_RATE,
                audio_channels=H3_AUDIO_CHANNELS, audio_samples=int(audio.shape[1]),
                audio_seconds=int(audio.shape[1]) / float(H3_AUDIO_SAMPLE_RATE),
                video_time_base="1/24000", video_pts_step=1000,
                anchor_sha256=req.anchor_sha256,
                last_image_sha256=req.last_image_sha256)
        finally:
            self._restore_step_hooks(patched)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class H3VideoStage(VideoStageContract):
    """Accepted external-stage transport with H3 request/progress semantics."""

    def __init__(self, name, recv_endpoint, coordinator_endpoint, abort_endpoint,
                 backend, default_width=1344, default_height=768,
                 default_seconds=5, max_seconds=15, default_steps=50,
                 max_steps=100, default_seed=42, perf_log=None):
        super().__init__(
            name=name, recv_endpoint=recv_endpoint,
            coordinator_endpoint=coordinator_endpoint,
            abort_endpoint=abort_endpoint, backend=backend,
            default_width=default_width, default_height=default_height,
            default_seconds=default_seconds, max_seconds=max_seconds,
            default_fps=H3_FPS, max_frames=H3_MAX_FRAMES,
            default_steps=default_steps, max_steps=max_steps,
            default_guidance=1.0, perf_log=perf_log)
        self.default_seed = int(default_seed)

    def parse_request(self, message) -> H3VideoRequest:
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
        if output_format != "mp4" or not isinstance(output_format, str):
            raise ValueError("video.output_format must be mp4")

        # H3 is guidance-distilled and jointly generates audio. Silently
        # dropping these controls or reference modalities would change intent.
        if "guidance_scale" in inputs:
            raise ValueError("video.guidance_scale is unsupported: H3 is guidance-distilled")
        if "negative_prompt" in inputs and inputs["negative_prompt"] not in (None, ""):
            raise ValueError("video.negative_prompt is unsupported by MiniMax-H3")
        for modality in ("audio", "video", "references"):
            if modality in inputs and inputs[modality] is not None:
                raise ValueError(
                    f"video.{modality} is unsupported by this t2va/fl2va stage; wrong modality")

        first = _decode_keyframe(inputs["image"], "image") if inputs.get("image") is not None else None
        last = _decode_keyframe(inputs["last_image"], "last_image") \
            if inputs.get("last_image") is not None else None
        anchor_explicit = inputs.get("anchor_explicit", False)
        last_explicit = inputs.get("last_anchor_explicit", False)
        if not isinstance(anchor_explicit, bool) or not isinstance(last_explicit, bool):
            raise ValueError("video.anchor_explicit/last_anchor_explicit must be boolean")
        if anchor_explicit and first is None:
            raise ValueError("explicit I2V anchor requires video.image bytes")
        if last_explicit and last is None:
            raise ValueError("explicit last-frame anchor requires video.last_image bytes")
        if "anchor_slot_index" in inputs:
            slot = inputs["anchor_slot_index"]
            if first is None or isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
                raise ValueError("video.anchor_slot_index requires image bytes and a nonnegative integer")
        anchor_hash = _validated_digest(first, inputs.get("anchor_sha256"), "anchor_sha256")
        last_hash = _validated_digest(last, inputs.get("last_image_sha256"), "last_image_sha256")

        if inputs.get("size") is None and first is not None:
            width = height = None  # native H3 first-keyframe aspect-ratio behavior
        else:
            width, height = parse_h3_size(
                inputs.get("size"), self.default_width, self.default_height)
        seconds = inputs.get("seconds", self.default_seconds)
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds < 1:
            raise ValueError("video.seconds must be a positive integer")
        if seconds > self.max_seconds:
            raise ValueError(f"video.seconds {seconds} exceeds max {self.max_seconds}")
        fps = inputs.get("fps", H3_FPS)
        if isinstance(fps, bool) or not isinstance(fps, int) or fps != H3_FPS:
            raise ValueError("video.fps must be exactly 24 for MiniMax-H3")
        if inputs.get("num_frames") is not None:
            num_frames = inputs["num_frames"]
            aligned = align_h3_num_frames(num_frames)
            if aligned != num_frames:
                raise ValueError("video.num_frames must exactly satisfy 17*n+5 for H3")
        else:
            num_frames = align_h3_num_frames(seconds * H3_FPS)
        steps = inputs.get("steps", inputs.get("num_inference_steps", self.default_steps))
        if isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= self.max_steps):
            raise ValueError(f"video.steps must be an integer in [1, {self.max_steps}]")
        seed = inputs.get("seed", self.default_seed)
        if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < 2**63):
            raise ValueError("video.seed must be an integer in [0, 2^63)")
        return H3VideoRequest(
            prompt=prompt.strip(), width=width, height=height, seconds=seconds,
            fps=H3_FPS, num_frames=num_frames, steps=steps, seed=seed,
            output_format="mp4", init_image_bytes=first, last_image_bytes=last,
            anchor_sha256=anchor_hash, last_image_sha256=last_hash)

    def complete_artifact(self, request_id, res: H3VideoResult):
        message = super().complete_artifact(request_id, res)
        message["result"].update({
            "backend": self.backend.backend_name,
            "seed": res.seed, "steps": res.steps,
            "conditioning": res.conditioning,
            "audio_sample_rate": res.audio_sample_rate,
            "audio_channels": res.audio_channels,
            "audio_samples": res.audio_samples,
            "audio_seconds": res.audio_seconds,
            "video_time_base": res.video_time_base,
            "video_pts_step": res.video_pts_step,
            "sha256": hashlib.sha256(res.mp4_bytes).hexdigest(),
        })
        if res.anchor_sha256 is not None:
            message["result"]["anchor_sha256"] = res.anchor_sha256
        if res.last_image_sha256 is not None:
            message["result"]["last_image_sha256"] = res.last_image_sha256
        return message

    def process(self, message, abort_flag):
        request_id = message.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            print("H3 video stage discarded submit without a request id", file=sys.stderr)
            return
        if abort_flag.is_set() or not self.running:
            return
        try:
            req = self.parse_request(message)
            self.write_perf({
                "event": "request_start", "request_id": request_id,
                "width": req.width, "height": req.height, "fps": H3_FPS,
                "num_frames": req.num_frames, "steps": req.steps,
                "seed": req.seed, "conditioning": req.conditioning,
            })

            def progress(step, total):
                if abort_flag.is_set() or not self.running:
                    return
                self.emit({
                    "type": "stream", "request_id": request_id,
                    "from_stage": self.name,
                    "chunk": {
                        "phase": "denoise", "step": int(step),
                        "total_steps": int(total),
                        "progress": float(step) / float(total),
                    },
                })

            res = self.backend.generate(req, abort_flag, progress_callback=progress)
            if abort_flag.is_set() or not self.running:
                return
            self.write_perf({
                "event": "request", "request_id": request_id,
                "bytes": len(res.mp4_bytes), "width": res.width,
                "height": res.height, "fps": res.fps, "frames": res.frames,
                "seconds": res.seconds, "audio_samples": res.audio_samples,
                "elapsed_s": round(res.elapsed_s, 3), "model": res.model,
                "revision": res.revision,
            })
            self.emit(self.complete_artifact(request_id, res))
        except RequestAborted as exc:
            self.write_perf({
                "event": "aborted", "request_id": request_id, "reason": str(exc)})
            return
        except Exception as exc:
            if abort_flag.is_set() or not self.running:
                return
            error = str(exc) or type(exc).__name__
            self.write_perf({"event": "error", "request_id": request_id, "error": error})
            self.emit(self.complete_error(request_id, error))

    def drain_outbox(self):
        """Drop queued progress/artifacts after abort or shutdown ownership ends."""
        while True:
            try:
                item = self.outbox.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, _VIDEO._Finished):
                self.inflight.discard(item.request_id)
                self.abort_flags.pop(item.request_id, None)
                self.aborted.pop(item.request_id, None)
                continue
            if not self.running:
                continue
            request_id = item.get("request_id") if isinstance(item, dict) else None
            flag = self.abort_flags.get(request_id)
            if request_id in self.aborted or (flag is not None and flag.is_set()):
                continue
            self.emit(item)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="video")
    parser.add_argument("--recv", required=True)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--abort", required=True)
    parser.add_argument("--model", required=True,
                        help="Explicit local MiniMax-H3 Diffusers root; never a Hub id")
    parser.add_argument("--model-id", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--default-width", type=int, default=1344)
    parser.add_argument("--default-height", type=int, default=768)
    parser.add_argument("--default-seconds", type=int, default=5)
    parser.add_argument("--max-seconds", type=int, default=15)
    parser.add_argument("--default-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--default-seed", type=int, default=42)
    parser.add_argument("--memory-reserve-margin", default="12GB")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--perf-log", default=None,
                        help="Optional caller-selected JSONL diagnostics path")
    args = parser.parse_args(argv)
    backend = DiffusersH3Backend(
        model_path=args.model, gpu=args.gpu, model_id=args.model_id or None,
        revision=args.revision or None, ffmpeg_bin=args.ffmpeg,
        memory_reserve_margin=args.memory_reserve_margin)
    stage = H3VideoStage(
        name=args.name, recv_endpoint=args.recv,
        coordinator_endpoint=args.coordinator, abort_endpoint=args.abort,
        backend=backend, default_width=args.default_width,
        default_height=args.default_height, default_seconds=args.default_seconds,
        max_seconds=args.max_seconds, default_steps=args.default_steps,
        max_steps=args.max_steps, default_seed=args.default_seed,
        perf_log=args.perf_log)

    def stop(signum, frame):
        stage.running = False
        for flag in list(stage.abort_flags.values()):
            flag.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        stage.start()
        stage.run()
    finally:
        stage.close()


if __name__ == "__main__":
    main()
