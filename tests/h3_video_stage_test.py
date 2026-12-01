#!/usr/bin/env python3
"""Offline contract tests for the optional MiniMax-H3 external video stage.

No test downloads weights or initializes CUDA. Diffusers/Torch are stubs, ZMQ
uses only test-owned IPC/loopback endpoints, and media checks use tiny runtime
fixtures in caller-selected temporary directories. Real H3 model fidelity,
quality, latency, and human review are NOT_RUN.
"""

import base64
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_PATH = REPO_ROOT / "python" / "umminfer_h3_video_stage.py"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


STAGE = load_module("umminfer_h3_video_stage", STAGE_PATH)

try:
    import numpy as np
except ImportError:
    np = None
try:
    from PIL import Image  # noqa: F401
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
try:
    import msgpack  # noqa: F401
    import zmq
    HAS_ZMQ = True
except ImportError:
    zmq = None
    HAS_ZMQ = False

HAS_MEDIA = np is not None and shutil.which("ffmpeg") is not None \
    and shutil.which("ffprobe") is not None
# Valid 1x1 RGB PNG, retained as compact text rather than a binary fixture.
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64


def message(**inputs):
    return {
        "request_id": "req-1:video",
        "data": {"request": {"inputs": inputs}},
    }


def make_stage(backend=None):
    if backend is None:
        backend = types.SimpleNamespace(
            spatial_align=32, temporal_stride=17,
            backend_name="stub-h3", model_id="stub-h3", revision="UNKNOWN")
    return STAGE.H3VideoStage(
        "video", "ipc://unused-recv", "ipc://unused-done",
        "ipc://unused-abort", backend)


class RequestContractTests(unittest.TestCase):
    def test_t2v_defaults_and_fixed_h3_settings(self):
        stage = make_stage()
        req = stage.parse_request(message(prompt="  a fox in snow  "))
        self.assertEqual(req.prompt, "a fox in snow")
        self.assertEqual((req.width, req.height), (1344, 768))
        self.assertEqual((req.fps, req.num_frames), (24, 124))
        self.assertEqual((req.seconds, req.steps, req.seed), (5, 50, 42))
        self.assertEqual(req.conditioning, "t2va")
        self.assertIsNone(req.init_image_bytes)

        req = stage.parse_request(message(
            prompt="waves", size="960x544", num_frames=141,
            steps=7, seed=2**63 - 1, output_format="mp4"))
        self.assertEqual((req.width, req.height), (960, 544))
        self.assertEqual((req.num_frames, req.steps), (141, 7))
        self.assertEqual(req.seed, 2**63 - 1)

    def test_frame_alignment_and_duration_envelope(self):
        self.assertEqual(STAGE.align_h3_num_frames(119), 124)
        self.assertEqual(STAGE.align_h3_num_frames(120), 124)
        self.assertEqual(STAGE.align_h3_num_frames(124), 124)
        self.assertEqual(STAGE.align_h3_num_frames(125), 141)
        self.assertEqual(STAGE.align_h3_num_frames(345), 345)
        for bad in (0, 1, 107, 346, 362, True, 124.0, "124"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                STAGE.align_h3_num_frames(bad)
        stage = make_stage()
        with self.assertRaisesRegex(ValueError, "17\*n\+5"):
            stage.parse_request(message(prompt="x", num_frames=125))
        with self.assertRaises(ValueError):
            stage.parse_request(message(prompt="x", seconds=15))

    def test_i2v_and_fl2va_exact_bytes_and_hashes(self):
        stage = make_stage()
        first_hash = hashlib.sha256(TINY_PNG).hexdigest()
        last = bytearray(TINY_PNG)
        last_hash = hashlib.sha256(last).hexdigest()
        req = stage.parse_request(message(
            prompt="animate", image=TINY_PNG, anchor_explicit=True,
            anchor_slot_index=0, anchor_sha256=first_hash))
        self.assertEqual(req.init_image_bytes, TINY_PNG)
        self.assertEqual(req.anchor_sha256, first_hash)
        self.assertIsNone(req.width)
        self.assertIsNone(req.height)
        self.assertEqual(req.conditioning, "fl2va-first")

        url = "data:image/png;base64," + base64.b64encode(TINY_PNG).decode("ascii")
        req = stage.parse_request(message(
            prompt="first to last", image=url, last_image=last,
            anchor_sha256=first_hash.upper(), last_image_sha256=last_hash,
            last_anchor_explicit=True, size="512x512"))
        self.assertEqual(req.conditioning, "fl2va-first-last")
        self.assertEqual(req.last_image_bytes, TINY_PNG)
        self.assertEqual(req.last_image_sha256, last_hash)

        req = stage.parse_request(message(
            prompt="end here", last_image=TINY_PNG,
            last_image_sha256=first_hash))
        self.assertEqual(req.conditioning, "fl2va-last")

    def test_malformed_wrong_modality_and_hash_inputs_fail_closed(self):
        stage = make_stage()
        digest = hashlib.sha256(TINY_PNG).hexdigest()
        cases = [
            {},
            {"prompt": " "},
            {"prompt": "x", "output_format": "webm"},
            {"prompt": "x", "fps": 16},
            {"prompt": "x", "fps": True},
            {"prompt": "x", "size": "500x480"},
            {"prompt": "x", "size": "4096x32"},
            {"prompt": "x", "size": "320x32"},
            {"prompt": "x", "steps": 0},
            {"prompt": "x", "seed": -1},
            {"prompt": "x", "seed": True},
            {"prompt": "x", "guidance_scale": 5.0},
            {"prompt": "x", "negative_prompt": "blurry"},
            {"prompt": "x", "audio": b"pcm"},
            {"prompt": "x", "video": b"mp4"},
            {"prompt": "x", "references": [TINY_PNG]},
            {"prompt": "x", "image": "https://example.invalid/a.png"},
            {"prompt": "x", "image": "data:audio/wav;base64,AAAA"},
            {"prompt": "x", "image": "data:image/png;base64,%%%"},
            {"prompt": "x", "image": b"not an image"},
            {"prompt": "x", "image": TINY_PNG, "anchor_explicit": "true"},
            {"prompt": "x", "anchor_explicit": True},
            {"prompt": "x", "anchor_sha256": digest},
            {"prompt": "x", "image": TINY_PNG, "anchor_sha256": "0" * 64},
            {"prompt": "x", "image": TINY_PNG, "anchor_sha256": "xyz"},
            {"prompt": "x", "last_image": TINY_PNG,
             "last_image_sha256": "0" * 64},
            {"prompt": "x", "last_anchor_explicit": True},
            {"prompt": "x", "image": TINY_PNG, "anchor_slot_index": -1},
        ]
        for inputs in cases:
            with self.assertRaises(ValueError, msg=repr(inputs)):
                stage.parse_request(message(**inputs))
        with self.assertRaises(ValueError):
            stage.parse_request({"request_id": "missing-data"})

    def test_complete_artifact_carries_audio_and_exact_hashes(self):
        stage = make_stage()
        result = STAGE.H3VideoResult(
            mp4_bytes=FAKE_MP4, width=96, height=64, fps=24, frames=6,
            seconds=0.25, model="h3-stub", revision="rev", elapsed_s=0.1,
            seed=7, steps=3, conditioning="fl2va-first-last",
            audio_sample_rate=32000, audio_channels=2, audio_samples=8000,
            audio_seconds=0.25, video_time_base="1/24000", video_pts_step=1000,
            anchor_sha256="a" * 64, last_image_sha256="b" * 64)
        done = stage.complete_artifact("req-art:video", result)
        self.assertEqual(done["type"], "complete")
        self.assertTrue(done["success"])
        artifact = done["result"]
        self.assertEqual(artifact["media_type"], "video")
        self.assertEqual(artifact["mime_type"], "video/mp4")
        self.assertEqual(artifact["data"], FAKE_MP4)
        self.assertEqual(artifact["sha256"], hashlib.sha256(FAKE_MP4).hexdigest())
        self.assertEqual(artifact["audio_sample_rate"], 32000)
        self.assertEqual(artifact["audio_channels"], 2)
        self.assertEqual(artifact["audio_samples"], 8000)
        self.assertEqual(artifact["video_time_base"], "1/24000")
        self.assertEqual(artifact["conditioning"], "fl2va-first-last")
        self.assertEqual(artifact["anchor_sha256"], "a" * 64)
        self.assertEqual(artifact["last_image_sha256"], "b" * 64)


class FakeCuda:
    def __init__(self):
        self.selected = []
        self.empty_calls = 0

    def is_available(self):
        return True

    def device_count(self):
        return 1

    def set_device(self, device):
        self.selected.append(device)

    def empty_cache(self):
        self.empty_calls += 1


class FakeGenerator:
    def __init__(self, device="cpu"):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


class FakeTorch:
    bfloat16 = object()

    def __init__(self):
        self.cuda = FakeCuda()
        self.generators = []

    @staticmethod
    def device(value):
        return value

    def Generator(self, device="cpu"):
        generator = FakeGenerator(device)
        self.generators.append(generator)
        return generator

    @contextmanager
    def inference_mode(self):
        yield


class FakeManager:
    instances = []

    def __init__(self):
        self.offload = []
        self.__class__.instances.append(self)

    def enable_auto_cpu_offload(self, **kwargs):
        self.offload.append(kwargs)


class FakeLoadPipeline:
    calls = []
    load_calls = []

    def __init__(self):
        self.progress = None

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.calls.append((args, kwargs))
        return cls()

    def load_components(self, **kwargs):
        self.__class__.load_calls.append(kwargs)

    def set_progress_bar_config(self, **kwargs):
        self.progress = kwargs


class OfflineLoadingTests(unittest.TestCase):
    def setUp(self):
        FakeLoadPipeline.calls = []
        FakeLoadPipeline.load_calls = []
        FakeManager.instances = []

    def _root(self, tmp):
        root = Path(tmp) / "model"
        root.mkdir()
        (root / "modular_model_index.json").write_text(json.dumps({
            "_class_name": "MiniMaxH3ModularPipeline",
            "transformer": ["diffusers", "MiniMaxH3Transformer3DModel", {
                "pretrained_model_name_or_path": "MiniMaxAI/MiniMax-H3",
                "subfolder": "transformer"}],
        }), encoding="utf-8")
        return root

    def test_explicit_local_root_offline_and_auto_offload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            torch = FakeTorch()
            diffusers = types.SimpleNamespace(
                MiniMaxH3ModularPipeline=FakeLoadPipeline,
                ComponentsManager=FakeManager)
            backend = STAGE.DiffusersH3Backend(
                root, gpu=0, torch_module=torch, diffusers_module=diffusers,
                memory_reserve_margin="9GB")
            backend.load()
            args, kwargs = FakeLoadPipeline.calls[0]
            self.assertEqual(args, (str(root.resolve()),))
            self.assertTrue(kwargs["local_files_only"])
            self.assertFalse(kwargs["trust_remote_code"])
            load = FakeLoadPipeline.load_calls[0]
            self.assertEqual(load["workflow"], "t2va")
            self.assertEqual(load["pretrained_model_name_or_path"], str(root.resolve()))
            self.assertTrue(load["local_files_only"])
            self.assertIs(load["dtype"], FakeTorch.bfloat16)
            self.assertEqual(FakeManager.instances[0].offload, [{
                "device": "cuda:0", "memory_reserve_margin": "9GB"}])
            self.assertEqual(backend.pipe.progress, {"disable": True})
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")

    def test_missing_or_remote_model_root_fails_before_pipeline_load(self):
        for path in (None, "", "MiniMaxAI/MiniMax-H3", "https://example.invalid/model"):
            with self.assertRaises(ValueError, msg=repr(path)):
                STAGE.resolve_local_model_root(path)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "modular_model_index"):
                STAGE.resolve_local_model_root(tmp)
            root = self._root(tmp)
            (root / "modular_model_index.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                STAGE.resolve_local_model_root(root)
        self.assertEqual(FakeLoadPipeline.calls, [])


class MiniMaxH3DenoiseStep:
    def __init__(self, pipe):
        self.pipe = pipe
        self.calls = 0
        self.sub_blocks = {}

    def loop_step(self, *args, **kwargs):
        self.calls += 1
        self.pipe.steps_run += 1
        if self.pipe.abort_at_step == self.pipe.steps_run:
            self.pipe.abort_flag.set()
        return args, kwargs


class FakeBlocks:
    def __init__(self, denoise):
        self.sub_blocks = {"denoise": denoise}


class FakeGenerationPipeline:
    def __init__(self, fail_audio=False, audio_key="audio", five_d=False):
        self.steps_run = 0
        self.abort_at_step = None
        self.abort_flag = None
        self.denoise = MiniMaxH3DenoiseStep(self)
        self.blocks = FakeBlocks(self.denoise)
        self.kwargs = []
        self.fail_audio = fail_audio
        self.audio_key = audio_key
        self.five_d = five_d

    def __call__(self, **kwargs):
        self.kwargs.append(kwargs)
        for _ in range(kwargs["num_inference_steps"]):
            self.denoise.loop_step()
        frames = np.zeros(
            (kwargs["num_frames"], kwargs["height"], kwargs["width"], 3),
            dtype=np.float32)
        frames[:, :, :, 0] = 0.25
        audio = np.full((1, 2, round(kwargs["num_frames"] / 24 * 32000)),
                        0.125, dtype=np.float32)
        # Real diffusers 0.43 VideoProcessor with output_type="np" stacks the
        # batch into a single 5D array (B, F, H, W, 3), not a frame list.
        videos = frames[None, ...] if self.five_d else [frames]
        results = {"videos": videos, self.audio_key: audio,
                   "sampling_rate": 32000}
        if self.fail_audio:
            results[self.audio_key] = None
        return results


@unittest.skipUnless(HAS_MEDIA and HAS_PIL, "numpy, Pillow, ffmpeg and ffprobe required")
class BackendGenerationTests(unittest.TestCase):
    def _backend(self, pipe):
        torch = FakeTorch()
        backend = STAGE.DiffusersH3Backend("unused", torch_module=torch)
        backend.pipe = pipe
        backend.model_id = "stub-h3"
        backend.revision = "stub-revision"
        return backend

    def _request(self, **changes):
        values = dict(
            prompt="a fox", width=96, height=64, seconds=5, fps=24,
            num_frames=6, steps=3, seed=7, output_format="mp4")
        values.update(changes)
        return STAGE.H3VideoRequest(**values)

    def test_t2v_seed_progress_and_joint_mp4(self):
        pipe = FakeGenerationPipeline()
        backend = self._backend(pipe)
        progress = []
        result = backend.generate(
            self._request(), threading.Event(),
            progress_callback=lambda step, total: progress.append((step, total)))
        self.assertEqual(progress, [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(backend._torch.generators[0].seed, 7)
        self.assertEqual(backend._torch.generators[0].device, "cpu")
        self.assertEqual(
            pipe.kwargs[0]["output"], ("videos", "audio", "sampling_rate"))
        self.assertNotIn("image", pipe.kwargs[0])
        self.assertNotIn("last_image", pipe.kwargs[0])
        self.assertEqual(result.frames, 6)
        self.assertEqual(result.audio_samples, 8000)
        self.assertTrue(STAGE.is_valid_mp4_header(result.mp4_bytes))
        self.assertNotIn("loop_step", self.denoise_dict(pipe))

    @staticmethod
    def denoise_dict(pipe):
        return pipe.denoise.__dict__

    def test_i2v_fl2va_conditioning_decodes_exact_images(self):
        pipe = FakeGenerationPipeline()
        backend = self._backend(pipe)
        digest = hashlib.sha256(TINY_PNG).hexdigest()
        result = backend.generate(self._request(
            init_image_bytes=TINY_PNG, last_image_bytes=TINY_PNG,
            anchor_sha256=digest, last_image_sha256=digest), threading.Event())
        kwargs = pipe.kwargs[0]
        self.assertEqual(kwargs["image"].size, (1, 1))
        self.assertEqual(kwargs["last_image"].size, (1, 1))
        self.assertEqual(kwargs["image"].mode, "RGB")
        self.assertEqual(result.conditioning, "fl2va-first-last")
        self.assertEqual(result.anchor_sha256, digest)
        self.assertEqual(result.last_image_sha256, digest)

    def test_abort_before_and_at_step_boundary(self):
        pipe = FakeGenerationPipeline()
        backend = self._backend(pipe)
        flag = threading.Event()
        flag.set()
        with self.assertRaises(STAGE.RequestAborted):
            backend.generate(self._request(), flag)
        self.assertEqual(pipe.steps_run, 0)

        flag = threading.Event()
        pipe.abort_flag = flag
        pipe.abort_at_step = 2
        progress = []
        with self.assertRaisesRegex(STAGE.RequestAborted, "step 2/3"):
            backend.generate(self._request(), flag,
                             progress_callback=lambda s, t: progress.append(s))
        self.assertEqual(pipe.steps_run, 2)
        self.assertEqual(progress, [1, 2])
        self.assertNotIn("loop_step", self.denoise_dict(pipe))

    def test_missing_native_audio_fails_instead_of_silent_substitution(self):
        pipe = FakeGenerationPipeline(fail_audio=True)
        backend = self._backend(pipe)
        with self.assertRaisesRegex(RuntimeError, "audio"):
            backend.generate(self._request(), threading.Event())

    def test_plural_audios_dict_key_is_accepted(self):
        # The spelling used by some H3 examples: out["videos"]/out["audios"].
        pipe = FakeGenerationPipeline(audio_key="audios")
        backend = self._backend(pipe)
        result = backend.generate(self._request(), threading.Event())
        self.assertEqual(result.frames, 6)
        self.assertEqual(result.audio_samples, 8000)
        self.assertTrue(STAGE.is_valid_mp4_header(result.mp4_bytes))

    def test_real_5d_np_video_array_generates_mp4(self):
        # End-to-end shape of diffusers 0.43 output_type="np": a stacked 5D
        # ndarray for videos plus the singular audio key.
        pipe = FakeGenerationPipeline(five_d=True)
        backend = self._backend(pipe)
        result = backend.generate(self._request(), threading.Event())
        self.assertEqual(result.frames, 6)
        self.assertEqual(result.audio_samples, 8000)
        self.assertTrue(STAGE.is_valid_mp4_header(result.mp4_bytes))

    def test_unpack_media_output_supports_dict_tuple_and_namespace(self):
        frames = np.zeros((6, 64, 96, 3), dtype=np.float32)
        frames[:, :, :, 0] = 0.25
        audio = np.full((1, 2, 8000), 0.125, dtype=np.float32)

        # Dict with the real 0.43 singular key.
        f, a = STAGE._normalise_media_output(
            {"videos": [frames], "audio": audio, "sampling_rate": 32000}, 6)
        self.assertEqual(f.shape, (6, 64, 96, 3))
        self.assertEqual(a.shape, (2, 8000))

        # Dict with the plural alias and a one-item wrapped audio list.
        f, a = STAGE._normalise_media_output(
            {"videos": [frames], "audios": [audio], "sampling_rate": 32000}, 6)
        self.assertEqual(a.shape, (2, 8000))

        # Positional tuple stub: (videos, audio, sampling_rate).
        f, a = STAGE._normalise_media_output(([frames], audio, 32000), 6)
        self.assertEqual(f.shape[0], 6)
        self.assertEqual(a.shape, (2, 8000))

        # SimpleNamespace stub with plural audio.
        ns = types.SimpleNamespace(
            videos=[frames], audios=audio, sampling_rate=32000)
        f, a = STAGE._normalise_media_output(ns, 6)
        self.assertEqual(a.shape, (2, 8000))

        # Real diffusers 0.43 np output: one stacked 5D array (1, F, H, W, 3).
        frames5d = frames[None, ...]
        f, a = STAGE._normalise_media_output(
            {"videos": frames5d, "audio": audio, "sampling_rate": 32000}, 6)
        self.assertEqual(f.shape, (6, 64, 96, 3))
        self.assertEqual(f.dtype, np.uint8)
        self.assertEqual(a.shape, (2, 8000))

        # A batch of size > 1 is rejected rather than silently concatenated.
        with self.assertRaisesRegex(RuntimeError, "exactly one video"):
            STAGE._normalise_media_output(
                {"videos": np.zeros((2, 6, 64, 96, 3), dtype=np.float32),
                 "audio": audio, "sampling_rate": 32000}, 6)

        with self.assertRaisesRegex(RuntimeError, "video output"):
            STAGE._normalise_media_output({}, 6)
        with self.assertRaisesRegex(RuntimeError, "32000"):
            STAGE._normalise_media_output(
                {"videos": [frames], "audio": audio, "sampling_rate": 44100}, 6)


@unittest.skipUnless(HAS_MEDIA, "numpy, ffmpeg and ffprobe required")
class MuxingTests(unittest.TestCase):
    def _media(self, frames=6):
        height, width = 64, 96
        video = np.zeros((frames, height, width, 3), dtype=np.uint8)
        for index in range(frames):
            video[index, :, :, 0] = 20 + index * 10
            video[index, :, :, 1] = 80
            video[index, :, :, 2] = 160
        samples = round(frames / 24 * 32000)
        t = np.arange(samples, dtype=np.float32) / 32000.0
        audio = np.stack((0.2 * np.sin(2 * np.pi * 440 * t),
                          0.2 * np.sin(2 * np.pi * 660 * t))).astype(np.float32)
        return video, audio

    def test_32khz_24fps_mux_and_decoded_pts_audio_video(self):
        video, audio = self._media()
        with tempfile.TemporaryDirectory() as tmp:
            mp4, width, height = STAGE.mux_h3_mp4(
                video, audio, 32000, work_dir=tmp)
            self.assertLessEqual(len(mp4), STAGE.MAX_VIDEO_ARTIFACT_BYTES)
            path = Path(tmp) / "evidence.mp4"
            path.write_bytes(mp4)
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-show_format",
                "-of", "json", str(path)], text=True, timeout=15))
            vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
            astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
            self.assertEqual((width, height), (96, 64))
            self.assertEqual(vstream["r_frame_rate"], "24/1")
            self.assertEqual(vstream["time_base"], "1/24000")
            self.assertEqual(int(vstream["nb_frames"]), 6)
            self.assertEqual(astream["sample_rate"], "32000")
            self.assertEqual(astream["channels"], 2)
            self.assertAlmostEqual(
                float(probe["format"]["duration"]), 0.25, delta=0.06)

            frame_info = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_frames", "-show_entries", "frame=best_effort_timestamp",
                "-of", "json", str(path)], text=True, timeout=15))
            self.assertEqual(
                [int(frame["best_effort_timestamp"]) for frame in frame_info["frames"]],
                [0, 1000, 2000, 3000, 4000, 5000])

            decoded_video = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], timeout=15)
            decoded = np.frombuffer(decoded_video, dtype=np.uint8).reshape(video.shape)
            self.assertEqual(decoded.shape, video.shape)
            self.assertLess(np.mean(np.abs(decoded.astype(float) - video)), 8.0)

            # AAC frames can expose codec padding past the MP4 stream's edit
            # list. Decode exactly the declared 0.25 s timeline; no source
            # sample is cut and the padding is not counted as native audio.
            decoded_audio = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                "-t", "0.25", "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"], timeout=15)
            pcm = np.frombuffer(decoded_audio, dtype="<f4")
            self.assertEqual(pcm.size % 2, 0)
            stereo = pcm.reshape(-1, 2).T
            self.assertEqual(stereo.shape[1], audio.shape[1])
            self.assertLess(np.mean(np.abs(stereo - audio)), 0.01)

    def test_cap_duration_and_abort_do_not_return_partial_artifacts(self):
        video, audio = self._media()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "exceeds 100 byte limit"):
                STAGE.mux_h3_mp4(video, audio, 32000, work_dir=tmp, max_bytes=100)
            with self.assertRaisesRegex(ValueError, "duration-mismatched"):
                STAGE.mux_h3_mp4(video, audio[:, :4000], 32000, work_dir=tmp)
            with self.assertRaisesRegex(ValueError, "stereo"):
                STAGE.mux_h3_mp4(video, audio[:1], 32000, work_dir=tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])

        flag = threading.Event()
        class AbortingFrames:
            def __len__(self):
                return len(video)
            def __getitem__(self, index):
                return video[index]
            def __iter__(self):
                for index, frame in enumerate(video):
                    if index == 1:
                        flag.set()
                    yield frame
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(STAGE.RequestAborted):
                STAGE.mux_h3_mp4(AbortingFrames(), audio, 32000,
                                 abort_flag=flag, work_dir=tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])


class StubStageBackend:
    spatial_align = 32
    temporal_stride = 17
    backend_name = "stub-h3"
    model_id = "stub-h3"
    revision = "stub-revision"

    def __init__(self, delay_s=0, fail=None, abort_after_generate=False):
        self.delay_s = delay_s
        self.fail = fail
        self.abort_after_generate = abort_after_generate
        self.calls = []
        self.started = threading.Event()
        self.aborted = threading.Event()

    def load(self):
        return

    def generate(self, req, abort_flag, progress_callback=None):
        self.calls.append(req)
        self.started.set()
        for step in range(1, req.steps + 1):
            if abort_flag.is_set():
                self.aborted.set()
                raise STAGE.RequestAborted("stub aborted before step")
            if self.delay_s:
                deadline = time.monotonic() + self.delay_s
                while time.monotonic() < deadline:
                    if abort_flag.is_set():
                        self.aborted.set()
                        raise STAGE.RequestAborted("stub aborted during step")
                    time.sleep(0.005)
            if progress_callback:
                progress_callback(step, req.steps)
        if self.fail:
            raise RuntimeError(self.fail)
        if abort_flag.is_set():
            self.aborted.set()
            raise STAGE.RequestAborted("stub aborted after generation")
        if self.abort_after_generate:
            abort_flag.set()
        return STAGE.H3VideoResult(
            mp4_bytes=FAKE_MP4, width=req.width or 96, height=req.height or 64,
            fps=24, frames=req.num_frames, seconds=req.num_frames / 24,
            model=self.model_id, revision=self.revision, elapsed_s=0.01,
            seed=req.seed, steps=req.steps, conditioning=req.conditioning,
            audio_sample_rate=32000, audio_channels=2,
            audio_samples=round(req.num_frames / 24 * 32000),
            audio_seconds=round(req.num_frames / 24 * 32000) / 32000,
            video_time_base="1/24000", video_pts_step=1000,
            anchor_sha256=req.anchor_sha256,
            last_image_sha256=req.last_image_sha256)


@unittest.skipUnless(HAS_ZMQ, "pyzmq and msgpack required")
class StageProtocolTests(unittest.TestCase):
    def setUp(self):
        self.pairs = []

    def tearDown(self):
        for pair in reversed(self.pairs):
            self._cleanup(pair)

    @staticmethod
    def _tcp_endpoint():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return f"tcp://127.0.0.1:{sock.getsockname()[1]}"

    def _start(self, backend, transport):
        tmp = tempfile.TemporaryDirectory(prefix="umm-h3-stage-")
        if transport == "ipc":
            recv_ep = f"ipc://{tmp.name}/recv"
            done_ep = f"ipc://{tmp.name}/done"
            abort_ep = f"ipc://{tmp.name}/abort"
        else:
            recv_ep, done_ep, abort_ep = (self._tcp_endpoint() for _ in range(3))
        ctx = zmq.Context()
        done = ctx.socket(zmq.PULL)
        done.RCVTIMEO = 5000
        done.bind(done_ep)
        abort = ctx.socket(zmq.PUB)
        abort.bind(abort_ep)
        stage = STAGE.H3VideoStage(
            "video", recv_ep, done_ep, abort_ep, backend,
            default_width=96, default_height=64, default_steps=3)
        stage.start()
        thread = threading.Thread(target=stage.run, daemon=True)
        thread.start()
        ready = STAGE.unpack_message(done.recv())
        self.assertEqual(ready, {"type": "stage_ready", "from_stage": "video"})
        submit = ctx.socket(zmq.PUSH)
        submit.connect(recv_ep)
        time.sleep(0.08)
        pair = dict(tmp=tmp, ctx=ctx, done=done, abort=abort, submit=submit,
                    stage=stage, thread=thread, shutdown=False)
        self.pairs.append(pair)
        return pair

    def _cleanup(self, pair):
        if not pair["shutdown"] and pair["thread"].is_alive():
            pair["submit"].send(STAGE.pack_message({"type": "shutdown"}))
        pair["thread"].join(timeout=5)
        self.assertFalse(pair["thread"].is_alive(), "stage did not shut down")
        for sock in (pair["done"], pair["abort"], pair["submit"]):
            sock.close(linger=0)
        pair["ctx"].term()
        pair["tmp"].cleanup()

    def _send(self, pair, request_id, **inputs):
        inputs.setdefault("prompt", "a fox")
        pair["submit"].send(STAGE.pack_message({
            "type": "submit", "request_id": request_id,
            "data": {"request": {"inputs": inputs}},
        }))

    def _receive(self, pair, timeout_ms=5000, keep_ready=False):
        pair["done"].RCVTIMEO = timeout_ms
        while True:
            msg = STAGE.unpack_message(pair["done"].recv())
            if not keep_ready and msg.get("type") == "stage_ready":
                continue
            return msg

    def _no_message(self, pair, timeout_ms=180):
        pair["done"].RCVTIMEO = timeout_ms
        with self.assertRaises(zmq.Again):
            while True:
                msg = STAGE.unpack_message(pair["done"].recv())
                if msg.get("type") != "stage_ready":
                    raise AssertionError(f"unexpected late stage frame: {msg}")

    def test_ipc_t2v_progress_error_and_recovery(self):
        backend = StubStageBackend()
        pair = self._start(backend, "ipc")
        self._send(pair, "ok:video", seed=9)
        progress = [self._receive(pair) for _ in range(3)]
        self.assertEqual([m["chunk"]["step"] for m in progress], [1, 2, 3])
        self.assertTrue(all(m["type"] == "stream" for m in progress))
        done = self._receive(pair)
        self.assertEqual(done["type"], "complete")
        self.assertEqual(done["request_id"], "ok:video")
        self.assertTrue(done["success"])
        self.assertEqual(done["result"]["seed"], 9)
        self.assertEqual(done["result"]["conditioning"], "t2va")
        self.assertEqual(done["result"]["audio_sample_rate"], 32000)

        self._send(pair, "bad:video", prompt="")
        failed = self._receive(pair)
        self.assertEqual(failed["type"], "complete")
        self.assertFalse(failed["success"])
        self.assertIn("video.prompt", failed["error"])

        backend.fail = "injected generation failure"
        self._send(pair, "generation-failure:video")
        for _ in range(3):
            self._receive(pair)
        failed = self._receive(pair)
        self.assertFalse(failed["success"])
        self.assertIn("injected generation failure", failed["error"])
        backend.fail = None

        self._send(pair, "recovered:video")
        for _ in range(3):
            self._receive(pair)
        recovered = self._receive(pair)
        self.assertTrue(recovered["success"])
        self.assertEqual(recovered["request_id"], "recovered:video")

    def test_tcp_fl2va_and_wrong_hash_failure(self):
        backend = StubStageBackend()
        pair = self._start(backend, "tcp")
        digest = hashlib.sha256(TINY_PNG).hexdigest()
        self._send(pair, "fl2va:video", image=TINY_PNG, last_image=TINY_PNG,
                   anchor_explicit=True, anchor_sha256=digest,
                   last_image_sha256=digest)
        for _ in range(3):
            self.assertEqual(self._receive(pair)["type"], "stream")
        done = self._receive(pair)
        self.assertTrue(done["success"])
        self.assertEqual(done["result"]["conditioning"], "fl2va-first-last")
        self.assertEqual(backend.calls[-1].init_image_bytes, TINY_PNG)
        self.assertEqual(backend.calls[-1].last_image_bytes, TINY_PNG)

        before = len(backend.calls)
        self._send(pair, "wrong-hash:video", image=TINY_PNG,
                   anchor_explicit=True, anchor_sha256="0" * 64)
        failed = self._receive(pair)
        self.assertFalse(failed["success"])
        self.assertIn("anchor_sha256", failed["error"])
        self.assertEqual(len(backend.calls), before)

    def test_abort_before_during_after_generation_and_recovery(self):
        backend = StubStageBackend(delay_s=0.04)
        pair = self._start(backend, "ipc")
        pair["abort"].send(STAGE.pack_message({
            "type": "abort", "request_id": "before:video"}))
        time.sleep(0.06)
        self._send(pair, "before:video")
        time.sleep(0.12)
        self.assertEqual(backend.calls, [])

        self._send(pair, "during:video")
        self.assertTrue(backend.started.wait(timeout=2))
        pair["abort"].send(STAGE.pack_message({
            "type": "abort", "request_id": "during:video"}))
        self.assertTrue(backend.aborted.wait(timeout=3))
        deadline = time.monotonic() + 2
        while pair["stage"].inflight and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(pair["stage"].inflight)
        self._no_message(pair)

        after_backend = StubStageBackend(abort_after_generate=True)
        after = self._start(after_backend, "tcp")
        self._send(after, "after:video")
        deadline = time.monotonic() + 2
        while after["stage"].inflight and time.monotonic() < deadline:
            time.sleep(0.01)
        self._no_message(after)
        self.assertEqual(len(after_backend.calls), 1)

        # A late abort cannot erase an already emitted owning complete or hurt
        # the next request.
        after_backend.abort_after_generate = False
        self._send(after, "complete:video")
        for _ in range(3):
            self._receive(after)
        done = self._receive(after)
        self.assertTrue(done["success"])
        after["abort"].send(STAGE.pack_message({
            "type": "abort", "request_id": "complete:video"}))
        self._send(after, "next:video")
        for _ in range(3):
            self._receive(after)
        next_done = self._receive(after)
        self.assertTrue(next_done["success"])
        self.assertEqual(next_done["request_id"], "next:video")

    def test_clean_shutdown_allows_fresh_stage_recovery(self):
        first = self._start(StubStageBackend(), "ipc")
        first["shutdown"] = True
        first["submit"].send(STAGE.pack_message({"type": "shutdown"}))
        first["thread"].join(timeout=5)
        self.assertFalse(first["thread"].is_alive())
        self._no_message(first)
        self.pairs.remove(first)
        self._cleanup(first)

        second = self._start(StubStageBackend(), "ipc")
        self._send(second, "after-restart:video")
        for _ in range(3):
            self._receive(second)
        done = self._receive(second)
        self.assertTrue(done["success"])
        self.assertEqual(done["request_id"], "after-restart:video")

    def test_shutdown_during_generation_has_no_late_terminal(self):
        backend = StubStageBackend(delay_s=0.15)
        pair = self._start(backend, "ipc")
        pair["shutdown"] = True
        self._send(pair, "shutdown:video")
        self.assertTrue(backend.started.wait(timeout=2))
        pair["submit"].send(STAGE.pack_message({"type": "shutdown"}))
        pair["thread"].join(timeout=5)
        self.assertFalse(pair["thread"].is_alive())
        self._no_message(pair)


class NativeDefaultIsolationTests(unittest.TestCase):
    def test_resident_config_and_native_wan_launcher_are_untouched_by_h3(self):
        config = json.loads((REPO_ROOT / "service" / "native-service.json").read_text(
            encoding="utf-8"))
        self.assertEqual(
            [entry["name"] for entry in config["native_stages"]],
            ["asr", "qwen38", "image", "tts"])
        video = next(entry for entry in config["optional_stages"]
                     if entry.get("name") == "video")
        self.assertEqual(video["launcher"], "python/umminfer_video_stage.py")
        self.assertNotIn("h3", json.dumps(config).lower())
        native = (REPO_ROOT / "python" / "umminfer_video_stage.py").read_text(
            encoding="utf-8")
        self.assertIn('parser.add_argument("--default-fps", type=int, default=16)', native)
        self.assertNotIn("h3_video", native)


if __name__ == "__main__":
    unittest.main(verbosity=2)
