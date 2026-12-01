#!/usr/bin/env python3
"""CPU-only MiniMax-H3-Image external-stage contract tests.

No test imports a real ML package, opens a GPU, or reads model weights. The
Diffusers pipeline, torch surface and image decoder are deterministic stubs.
When pyzmq/msgpack are installed, the same tests drive real in-process ZeroMQ
over both IPC and loopback TCP endpoints.
"""

import hashlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FLUX = load_module(
    "umminfer_flux2_stage", REPO_ROOT / "python" / "umminfer_flux2_stage.py")
sys.path.insert(0, str(REPO_ROOT / "python"))
H3 = load_module(
    "umminfer_h3_image_stage", REPO_ROOT / "python" / "umminfer_h3_image_stage.py")

try:
    import msgpack
    import zmq
    HAS_ZMQ = True
except ImportError:
    HAS_ZMQ = False

TINY_PNG = FLUX.encode_png(16, 16, bytes(16 * 16 * 3))
OTHER_PNG = FLUX.encode_png(16, 16, bytes([1]) * 16 * 16 * 3)
THIRD_PNG = FLUX.encode_png(16, 16, bytes([2]) * 16 * 16 * 3)


def submit(request_id, **inputs):
    return {
        "type": "submit", "request_id": request_id,
        "data": {"request": {"inputs": inputs}},
    }


class StubImage:
    def __init__(self, size=(256, 256), raw=None, fill=0):
        self.size = tuple(size)
        self.raw = raw
        self.fill = fill

    def convert(self, mode):
        assert mode == "RGB"
        return self

    def save(self, sink, format):
        assert format == "PNG"
        width, height = self.size
        rgb = bytes([(self.fill + index) & 0xFF
                     for index in range(width * height * 3)])
        sink.write(FLUX.encode_png(width, height, rgb))


class StubGenerator:
    def __init__(self, device):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


class StubTensor:
    """Minimal tensor stand-in that records the device a move targets."""

    def __init__(self, device="cpu"):
        self.device = device

    def to(self, device):
        return StubTensor(device)


class StubModule:
    """Stand-in for a pipeline component with a ``.to()`` and ``.model``."""

    def __init__(self, name):
        self.name = name
        self.to_devices = []
        self.model = StubEncoderModel()
        self.forward_calls = 0

    def to(self, device):
        self.to_devices.append(device)
        return self

    def forward(self, hidden_states=None, token_tags=None, position_ids=None,
                image_indices=None, text_indices=None, **kwargs):
        # Mirrors MiniMaxH3ImageTransformer2DModel.forward: the real denoise
        # block inspects this signature and passes only declared fields.
        self.forward_calls += 1
        self.last_forward_kwargs = {
            "token_tags": token_tags, "position_ids": position_ids,
            "image_indices": image_indices, "text_indices": text_indices,
            **kwargs}
        return "stub-forward"


class StubEncoderModel:
    def __init__(self):
        self.forward_calls = []

    def forward(self, **kwargs):
        self.forward_calls.append(kwargs)
        return "stub-encoder-output"


class StubCuda:
    def __init__(self, device_count=1):
        self.selected = []
        self.empty_calls = 0
        self._device_count = device_count

    def is_available(self):
        return True

    def device_count(self):
        return self._device_count

    def set_device(self, gpu):
        self.selected.append(gpu)

    def empty_cache(self):
        self.empty_calls += 1


class StubTorch:
    bfloat16 = "bf16"

    def __init__(self, device_count=1):
        self.cuda = StubCuda(device_count)
        self.inference_calls = 0

    @staticmethod
    def device(value):
        return value

    @staticmethod
    def is_tensor(value):
        return isinstance(value, StubTensor)

    def Generator(self, device):
        return StubGenerator(device)

    def inference_mode(self):
        stub = self

        class InferenceMode:
            def __enter__(self):
                stub.inference_calls += 1

            def __exit__(self, *args):
                return False

        return InferenceMode()


class StubComponentsManager:
    instances = []

    def __init__(self):
        self.offload_calls = 0
        self.offload_kwargs = []
        self.instances.append(self)

    def enable_auto_cpu_offload(self, **kwargs):
        self.offload_calls += 1
        self.offload_kwargs.append(kwargs)


class StubPipeline:
    instances = []
    load_calls = []

    def __init__(self):
        self.calls = []
        self.load_kwargs = None
        self.load_root = None
        self.progress = None
        self.abort_at = None
        self.abort_flag = None
        self.force_output_size = None
        self.return_empty = False
        self.return_namespace = False
        self.instances.append(self)

    @classmethod
    def from_pretrained(cls, root, **kwargs):
        pipe = cls()
        pipe.load_root = root
        pipe.load_kwargs = kwargs
        pipe.modular_index = json.loads(
            (Path(root) / "modular_model_index.json").read_text(encoding="utf-8"))
        return pipe

    def load_components(self, **kwargs):
        type(self).load_calls.append(kwargs)
        # Mirror the real pipeline: loaded components become pipe attributes.
        self.text_encoder = StubModule("text_encoder")
        self.transformer = StubModule("transformer")
        self.vae = StubModule("vae")
        self._component_specs = {
            "text_encoder": object(), "tokenizer": object(),
            "processor": object(), "vae": object(),
            "transformer": object(), "scheduler": object(),
        }

    def set_progress_bar_config(self, **kwargs):
        self.progress = kwargs

    def to(self, device):
        raise AssertionError("auto-offload pipeline must not be moved with .to()")

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        # Mirror the real modular denoise loop (minimax_h3_image/denoise.py):
        # one transformer forward per step, with signature-filtered packed
        # sequence fields. The backend wraps transformer.forward for abort.
        transformer = getattr(self, "transformer", None)
        for step in range(kwargs["num_inference_steps"]):
            if self.abort_at == step and self.abort_flag is not None:
                self.abort_flag.set()
            if transformer is not None:
                declared = set(inspect.signature(transformer.forward).parameters)
                fields = {
                    "token_tags": f"tags-{step}",
                    "position_ids": f"pos-{step}",
                    "image_indices": f"img-{step}",
                    "text_indices": f"txt-{step}"}
                extra = {key: value for key, value in fields.items()
                         if key in declared}
                transformer.forward(hidden_states=f"latents-{step}", **extra)
        if self.return_empty:
            return types.SimpleNamespace(images=[])
        seed = kwargs["generator"].seed
        image = StubImage(
            size=self.force_output_size or (kwargs["width"], kwargs["height"]),
            fill=seed & 0xFF)
        if self.return_namespace or kwargs.get("output") != "images":
            return types.SimpleNamespace(images=[image])
        # Real Diffusers 0.43 with output="images" returns the image list.
        return [image]


class StubPipelineWithoutLoadComponents(StubPipeline):
    """A stub pipeline from an older surface without load_components."""

    load_components = None


class StubDiffusers:
    MiniMaxH3ImageModularPipeline = StubPipeline
    ComponentsManager = StubComponentsManager


class StubBackend:
    align = 16
    model_id = "h3-contract-stub"
    revision = "UNKNOWN"
    backend_name = "stub"

    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.aborted = threading.Event()
        self.closed = 0

    def load(self):
        return

    def close(self):
        self.closed += 1

    def generate(self, req, abort_flag):
        self.calls.append(req)
        if req.prompt == "fail":
            raise RuntimeError("injected H3 backend failure")
        if req.prompt in ("slow", "shutdown"):
            self.started.set()
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                if abort_flag.is_set():
                    self.aborted.set()
                    raise H3.RequestAborted("aborted in contract stub")
                time.sleep(0.005)
            raise AssertionError("contract stub was not aborted")
        if abort_flag.is_set():
            raise H3.RequestAborted("aborted before contract stub output")
        seed = req.seed if req.seed is not None else 7
        png = FLUX.encode_png(
            req.width, req.height,
            bytes([seed & 0xFF]) * req.width * req.height * 3)
        return FLUX.Flux2Result(
            png_bytes=png, width=req.width, height=req.height,
            steps=req.steps, seed=seed, model=self.model_id,
            revision=self.revision, backend=self.backend_name,
            elapsed_s=0.001, denoise_ms=0.5)


def make_stage(backend=None):
    return H3.H3ImageStage(
        "image", "ipc://unused-recv", "ipc://unused-done", "ipc://unused-abort",
        backend or StubBackend(), default_width=256, default_height=256)


def make_model_root(root):
    root = Path(root)
    for name in ("transformer", "text_encoder"):
        (root / name).mkdir(parents=True)
        (root / name / "config.json").write_text("{}", encoding="utf-8")
    index = {
        "_class_name": "MiniMaxH3ImageModularPipeline",
        "transformer": {
            "class_name": "MiniMaxH3ImageTransformer",
            "pretrained_model_name_or_path": "MiniMaxAI/MiniMax-H3-Image",
            "subfolder": "transformer",
        },
        "nested": {
            "text_encoder": {
                "class_name": "TextEncoder",
                "pretrained_model_name_or_path": "example/remote-text-encoder",
                "subfolder": "text_encoder",
            },
        },
    }
    (root / "modular_model_index.json").write_text(
        json.dumps(index), encoding="utf-8")
    (root / "tokenizer").mkdir()
    (root / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    return root


class RequestContractTests(unittest.TestCase):
    def test_frozen_defaults_seed_and_content_addressed_complete(self):
        stage = make_stage()
        parsed = stage.parse_request(submit("r", prompt="  a lantern  ", seed=42))
        self.assertEqual(parsed.prompt, "a lantern")
        self.assertEqual(parsed.steps, 6)
        self.assertEqual(parsed.guidance_scale, 1.0)
        self.assertEqual((parsed.width, parsed.height), (256, 256))
        self.assertEqual(parsed.reference_bytes, ())

        png = FLUX.encode_png(256, 256, bytes(256 * 256 * 3))
        result = FLUX.Flux2Result(
            png_bytes=png, width=256, height=256, steps=6, seed=42,
            model="h3", revision="rev", backend="stub",
            elapsed_s=0.1, denoise_ms=2.0)
        complete = stage.complete_artifact("r", result)
        artifact = complete["result"]
        self.assertTrue(complete["success"])
        self.assertEqual(artifact["data"], png)
        self.assertEqual(artifact["bytes"], len(png))
        self.assertEqual(artifact["sha256"], hashlib.sha256(png).hexdigest())
        self.assertEqual(artifact["size"], "256x256")
        self.assertEqual(artifact["steps"], 6)

    def test_single_and_ordered_multi_reference_hashes(self):
        stage = make_stage()
        single = stage.parse_request(submit("single", prompt="edit", image=TINY_PNG))
        self.assertEqual(single.reference_bytes, (TINY_PNG,))
        self.assertEqual(single.image_bytes, TINY_PNG)

        multi = stage.parse_request(submit(
            "multi", prompt="combine", images=[THIRD_PNG, TINY_PNG, OTHER_PNG]))
        self.assertEqual(multi.reference_bytes, (THIRD_PNG, TINY_PNG, OTHER_PNG))
        self.assertEqual(multi.reference_sha256, tuple(
            hashlib.sha256(raw).hexdigest()
            for raw in (THIRD_PNG, TINY_PNG, OTHER_PNG)))

    def test_explicit_anchor_binds_exact_first_reference(self):
        stage = make_stage()
        digest = hashlib.sha256(TINY_PNG).hexdigest()
        parsed = stage.parse_request(submit(
            "anchor", prompt="same character", images=[TINY_PNG, OTHER_PNG],
            anchor_explicit=True, anchor_slot_index=3, anchor_sha256=digest))
        self.assertEqual(parsed.anchor_slot_index, 3)
        self.assertEqual(parsed.anchor_sha256, digest)
        self.assertEqual(parsed.reference_sha256[0], digest)

    def test_fail_closed_inputs_emit_one_failure_without_generation(self):
        digest = hashlib.sha256(TINY_PNG).hexdigest()
        invalid = [
            {"prompt": ""},
            {"prompt": "x", "steps": 4},
            {"prompt": "x", "num_inference_steps": 7},
            {"prompt": "x", "steps": True},
            {"prompt": "x", "steps": 6, "num_inference_steps": 5},
            {"prompt": "x", "guidance_scale": 0.0},
            {"prompt": "x", "guidance": 4.0},
            {"prompt": "x", "guidance_scale": float("nan")},
            {"prompt": "x", "seed": -1},
            {"prompt": "x", "seed": True},
            {"prompt": "x", "output_format": "jpeg"},
            {"prompt": "x", "image": None},
            {"prompt": "x", "images": []},
            {"prompt": "x", "images": TINY_PNG},
            {"prompt": "x", "image": TINY_PNG, "images": [OTHER_PNG]},
            {"prompt": "x", "images": [TINY_PNG, TINY_PNG]},
            {"prompt": "x", "images": [TINY_PNG] * 17},
            {"prompt": "x", "image": b"GIF89a-not-an-image"},
            {"prompt": "x", "image": 42},
            {"prompt": "x", "video_url": "wrong-modality"},
            {"prompt": "x", "anchor_crop": "center_cover"},
            {"prompt": "x", "anchor_explicit": True,
             "anchor_slot_index": 0, "anchor_sha256": digest},
            {"prompt": "x", "image": TINY_PNG, "anchor_explicit": True,
             "anchor_slot_index": 0, "anchor_sha256": "0" * 64},
            {"prompt": "x", "image": TINY_PNG + b"tampered",
             "anchor_explicit": True, "anchor_slot_index": 0,
             "anchor_sha256": digest},
            {"prompt": "x", "image": TINY_PNG, "anchor_explicit": "true",
             "anchor_slot_index": 0, "anchor_sha256": digest},
            {"prompt": "x", "image": TINY_PNG, "anchor_explicit": True,
             "anchor_slot_index": -1, "anchor_sha256": digest},
            {"prompt": "x", "image": TINY_PNG, "anchor_sha256": digest},
        ]
        for inputs in invalid:
            with self.subTest(inputs=repr(inputs)[:180]):
                backend = StubBackend()
                stage = make_stage(backend)
                emitted = []
                stage.emit = emitted.append
                stage.process(submit("bad", **inputs), threading.Event())
                self.assertEqual(backend.calls, [])
                self.assertEqual(len(emitted), 1)
                self.assertFalse(emitted[0]["success"])
                self.assertEqual(emitted[0]["result"], {})

    def test_queued_result_is_suppressed_after_abort_or_shutdown(self):
        stage = make_stage()
        emitted = []
        stage.emit = emitted.append
        png = TINY_PNG
        result = FLUX.Flux2Result(
            png_bytes=png, width=16, height=16, steps=6, seed=1,
            model="h3", revision="r", backend="stub",
            elapsed_s=0.1, denoise_ms=0.1)
        stage.outbox.put(stage.complete_artifact("cancelled", result))
        stage.aborted["cancelled"] = time.monotonic() + 60
        stage.drain_outbox()
        stage.outbox.put(stage.complete_artifact("shutdown", result))
        stage.running = False
        stage.drain_outbox()
        self.assertEqual(emitted, [])


class DiffusersBackendTests(unittest.TestCase):
    def setUp(self):
        StubPipeline.instances = []
        StubPipeline.load_calls = []
        StubComponentsManager.instances = []
        self.tmp = tempfile.TemporaryDirectory(prefix="umm-h3-backend-test-")
        self.root = make_model_root(Path(self.tmp.name) / "model")
        self.torch = StubTorch()
        self.backend = H3.DiffusersH3ImageBackend(
            self.root, gpu=0, torch_module=self.torch,
            diffusers_module=StubDiffusers,
            image_opener=lambda stream: StubImage(raw=stream.read()))

    def tearDown(self):
        self.backend.close()
        self.tmp.cleanup()

    def test_offline_resolution_auto_offload_and_six_cfg_free_steps(self):
        self.backend.load()
        pipe = self.backend.pipe
        manager = self.backend.components_manager
        self.assertEqual(manager.offload_calls, 1)
        self.assertEqual(pipe.load_kwargs["local_files_only"], True)
        self.assertEqual(pipe.load_kwargs["torch_dtype"], "bf16")
        self.assertIs(pipe.load_kwargs["components_manager"], manager)
        self.assertEqual(pipe.progress, {"disable": True})
        # Real Diffusers 0.43 loads component weights via load_components
        # after from_pretrained; the stage must call it with bf16/offline.
        self.assertEqual(StubPipeline.load_calls, [
            {"dtype": StubTorch.bfloat16, "local_files_only": True}])
        self.assertEqual(self.torch.cuda.selected, [0])
        self.assertEqual(pipe.modular_index["_class_name"],
                         "MiniMaxH3ImageModularPipeline")
        for component in (
                pipe.modular_index["transformer"],
                pipe.modular_index["nested"]["text_encoder"]):
            self.assertEqual(component["pretrained_model_name_or_path"],
                             str(self.root.resolve()))
            self.assertTrue((Path(component["pretrained_model_name_or_path"])
                             / component["subfolder"]).is_dir())
        self.assertTrue((Path(pipe.load_root) / "tokenizer").is_symlink())

        req = H3.H3ImageRequest(prompt="a lantern", width=256, height=256, seed=42)
        first = self.backend.generate(req, threading.Event())
        second = self.backend.generate(req, threading.Event())
        self.assertEqual(first.png_bytes, second.png_bytes)
        self.assertEqual(first.steps, 6)
        self.assertEqual(first.seed, 42)
        self.assertEqual(H3.png_dimensions(first.png_bytes)[:2], (256, 256))
        self.assertEqual(hashlib.sha256(first.png_bytes).hexdigest(),
                         hashlib.sha256(second.png_bytes).hexdigest())
        for call in pipe.calls:
            self.assertEqual(call["num_inference_steps"], 6)
            self.assertEqual(call["guidance_scale"], 1.0)
            self.assertNotIn("image", call)
            self.assertNotIn("images", call)
            self.assertEqual(call["generator"].seed, 42)

        overlay = Path(pipe.load_root)
        self.backend.close()
        self.assertFalse(overlay.exists())

    def test_single_and_multi_reference_order_reaches_pipeline_exactly(self):
        self.backend.load()
        single = H3.H3ImageRequest(
            prompt="edit", width=256, height=256, seed=7,
            reference_bytes=(TINY_PNG,),
            reference_sha256=(hashlib.sha256(TINY_PNG).hexdigest(),))
        self.backend.generate(single, threading.Event())
        single_call = self.backend.pipe.calls[-1]
        # Diffusers 0.43 reads the singular `image` input for one reference.
        self.assertEqual(single_call["image"].raw, TINY_PNG)
        self.assertNotIn("images", single_call)
        self.assertEqual(single_call["output"], "images")

        ordered = (THIRD_PNG, TINY_PNG, OTHER_PNG)
        multi = H3.H3ImageRequest(
            prompt="edit", width=256, height=256, seed=7,
            reference_bytes=ordered,
            reference_sha256=tuple(hashlib.sha256(x).hexdigest() for x in ordered))
        self.backend.generate(multi, threading.Event())
        multi_call = self.backend.pipe.calls[-1]
        # Multiple references travel as a list under the same singular `image`
        # key: MiniMaxH3ImageBlocks triggers image_conditioned on `image`.
        self.assertNotIn("images", multi_call)
        self.assertEqual([image.raw for image in multi_call["image"]], list(ordered))
        self.assertEqual(multi_call["num_inference_steps"], 6)
        self.assertEqual(multi_call["guidance_scale"], 1.0)

    def test_stub_namespace_images_output_is_accepted(self):
        self.backend.load()
        self.backend.pipe.return_namespace = True
        req = H3.H3ImageRequest(prompt="edit", width=256, height=256, seed=7,
                               reference_bytes=(TINY_PNG,),
                               reference_sha256=("unused",))
        result = self.backend.generate(req, threading.Event())
        self.assertEqual(H3.png_dimensions(result.png_bytes)[:2], (256, 256))

    def test_extract_single_image_accepts_list_dict_and_namespace(self):
        image = StubImage(size=(8, 8))
        self.assertIs(H3.extract_single_pipeline_image([image]), image)
        self.assertIs(H3.extract_single_pipeline_image({"images": [image]}), image)
        self.assertIs(
            H3.extract_single_pipeline_image(types.SimpleNamespace(images=[image])),
            image)
        for bad in ([], {"images": []}, types.SimpleNamespace(images=[]),
                    [image, image], types.SimpleNamespace(images=[image, image])):
            with self.assertRaisesRegex(RuntimeError, "exactly one image"):
                H3.extract_single_pipeline_image(bad)

    def test_step_level_abort_raises_from_transformer_hook_and_restores(self):
        self.backend.load()
        flag = threading.Event()
        pipe = self.backend.pipe
        pipe.abort_at = 2
        pipe.abort_flag = flag
        req = H3.H3ImageRequest(prompt="cancel", width=256, height=256, seed=1)
        with self.assertRaisesRegex(H3.RequestAborted, "step 3/6"):
            self.backend.generate(req, flag)
        # The wrapped original forward ran only for steps 0 and 1; the step-3
        # wrapper raised before the underlying transformer forward.
        self.assertEqual(pipe.transformer.forward_calls, 2)
        self.assertEqual(
            pipe.transformer.last_forward_kwargs["token_tags"], "tags-1")
        # The hook is restored on exit: the original forward is callable again.
        pipe.transformer.forward(
            token_tags="t", position_ids="p", image_indices="i",
            text_indices="x", step=99)
        self.assertEqual(pipe.transformer.forward_calls, 3)
        self.assertGreaterEqual(self.torch.cuda.empty_calls, 1)

    def test_abort_before_diffusion_still_raises(self):
        self.backend.load()
        flag = threading.Event()
        flag.set()
        req = H3.H3ImageRequest(prompt="cancel", width=256, height=256, seed=1)
        with self.assertRaises(H3.RequestAborted):
            self.backend.generate(req, flag)
        self.assertEqual(self.backend.pipe.transformer.forward_calls, 0)

    def test_bad_output_and_decode_fail_closed(self):
        self.backend.load()
        req = H3.H3ImageRequest(prompt="bad", width=256, height=256, seed=1)
        self.backend.pipe.force_output_size = (512, 512)
        with self.assertRaisesRegex(RuntimeError, "expected 256x256"):
            self.backend.generate(req, threading.Event())
        self.backend.pipe.force_output_size = None
        self.backend.pipe.return_empty = True
        with self.assertRaisesRegex(RuntimeError, "exactly one image"):
            self.backend.generate(req, threading.Event())

        calls = len(self.backend.pipe.calls)
        self.backend._image_opener = lambda stream: (_ for _ in ()).throw(
            ValueError("malformed reference"))
        bad_ref = H3.H3ImageRequest(
            prompt="bad ref", width=256, height=256, seed=1,
            reference_bytes=(TINY_PNG,), reference_sha256=("unused",))
        with self.assertRaisesRegex(ValueError, "malformed reference"):
            self.backend.generate(bad_ref, threading.Event())
        self.assertEqual(len(self.backend.pipe.calls), calls)

    def test_missing_or_escaping_local_components_fail_before_ml_import(self):
        missing = H3.DiffusersH3ImageBackend(
            Path(self.tmp.name) / "absent", torch_module=self.torch,
            diffusers_module=StubDiffusers)
        with self.assertRaisesRegex(ValueError, "existing local model"):
            missing.load()

        index_path = self.root / "modular_model_index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["transformer"]["pretrained_model_name_or_path"] = "../outside"
        index_path.write_text(json.dumps(index), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "escapes|missing"):
            self.backend.load()


class DualGpuResidentTests(unittest.TestCase):
    """--text-encoder-gpu split residency: no offload, pinned devices, wrapper."""

    def setUp(self):
        StubPipeline.instances = []
        StubPipeline.load_calls = []
        StubComponentsManager.instances = []
        self.tmp = tempfile.TemporaryDirectory(prefix="umm-h3-dual-test-")
        self.root = make_model_root(Path(self.tmp.name) / "model")
        self.torch = StubTorch(device_count=2)

    def _backend(self, **kwargs):
        options = dict(
            model_path=self.root, gpu=0, torch_module=self.torch,
            diffusers_module=StubDiffusers,
            image_opener=lambda stream: StubImage(raw=stream.read()))
        options.update(kwargs)
        return H3.DiffusersH3ImageBackend(**options)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dual_gpu_pins_components_and_wraps_encoder_forward(self):
        backend = self._backend(text_encoder_gpu=1)
        try:
            backend.load()
            manager = backend.components_manager
            pipe = backend.pipe
            self.assertEqual(manager.offload_calls, 0,
                             "dual-card mode must not enable CPU auto-offload")
            self.assertEqual(StubPipeline.load_calls, [
                {"dtype": StubTorch.bfloat16, "local_files_only": True}])
            self.assertEqual(pipe.text_encoder.to_devices, ["cuda:1"])
            self.assertEqual(pipe.transformer.to_devices, ["cuda:0"])
            self.assertEqual(pipe.vae.to_devices, ["cuda:0"])
            # Execution-device spec order puts the transformer (main GPU) first.
            self.assertEqual(
                list(pipe._component_specs)[:3],
                ["transformer", "vae", "text_encoder"])
            # The wrapped submodule forward moves input tensors to the encoder GPU.
            model = pipe.text_encoder.model
            sent = StubTensor("cuda:0")
            model.forward(input_ids=sent)
            recorded = model.forward_calls[-1]["input_ids"]
            self.assertIsInstance(recorded, StubTensor)
            self.assertEqual(recorded.device, "cuda:1")
            self.assertEqual(sent.device, "cuda:0", "wrapper must not mutate inputs")
        finally:
            backend.close()

    def test_dual_gpu_multi_reference_generate_uses_image_list(self):
        backend = self._backend(text_encoder_gpu=1)
        try:
            backend.load()
            ordered = (THIRD_PNG, TINY_PNG)
            digest = lambda raw: hashlib.sha256(raw).hexdigest()
            req = H3.H3ImageRequest(
                prompt="same character", width=256, height=256, seed=11,
                reference_bytes=ordered,
                reference_sha256=tuple(digest(raw) for raw in ordered))
            result = backend.generate(req, threading.Event())
            self.assertEqual(H3.png_dimensions(result.png_bytes)[:2], (256, 256))
            call = backend.pipe.calls[-1]
            self.assertEqual(call["output"], "images")
            self.assertEqual([image.raw for image in call["image"]], list(ordered))
            self.assertNotIn("images", call)
        finally:
            backend.close()

    def test_text_encoder_gpu_equal_to_gpu_keeps_auto_offload(self):
        backend = self._backend(text_encoder_gpu=0)
        try:
            backend.load()
            self.assertEqual(backend.components_manager.offload_calls, 1)
            self.assertFalse(backend.dual_gpu_resident)
            # No explicit placement in single-card mode.
            self.assertEqual(backend.pipe.text_encoder.to_devices, [])
        finally:
            backend.close()

    def test_text_encoder_gpu_out_of_range_fails_before_overlay(self):
        backend = self._backend(text_encoder_gpu=3)
        with self.assertRaisesRegex(RuntimeError, "text-encoder-gpu"):
            backend.load()
        self.assertIsNone(backend._overlay)
        backend.close()

    def test_pipeline_without_load_components_falls_back(self):
        diffusers = types.SimpleNamespace(
            MiniMaxH3ImageModularPipeline=StubPipelineWithoutLoadComponents,
            ComponentsManager=StubComponentsManager)
        backend = self._backend(diffusers_module=diffusers)
        try:
            backend.load()
            self.assertEqual(backend.components_manager.offload_calls, 1)
            req = H3.H3ImageRequest(prompt="legacy stub", width=256, height=256,
                                   seed=3)
            result = backend.generate(req, threading.Event())
            self.assertTrue(result.png_bytes)
        finally:
            backend.close()


@unittest.skipUnless(HAS_ZMQ, "pyzmq and msgpack required for local socket tests")
class SocketContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="umm-h3-socket-test-")
        self.resources = []

    def tearDown(self):
        for cleanup in reversed(self.resources):
            cleanup()
        self.tmp.cleanup()

    def free_tcp_endpoint(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return f"tcp://127.0.0.1:{sock.getsockname()[1]}"

    def start_pair(self, transport, backend):
        if transport == "ipc":
            base = Path(self.tmp.name)
            recv_ep = f"ipc://{base}/image"
            done_ep = f"ipc://{base}/done"
            abort_ep = f"ipc://{base}/abort"
        else:
            recv_ep, done_ep, abort_ep = (self.free_tcp_endpoint() for _ in range(3))
        ctx = zmq.Context()
        done = ctx.socket(zmq.PULL)
        done.RCVTIMEO = 3000
        done.LINGER = 0
        done.bind(done_ep)
        abort = ctx.socket(zmq.PUB)
        abort.LINGER = 0
        abort.bind(abort_ep)
        stage = H3.H3ImageStage(
            "image", recv_ep, done_ep, abort_ep, backend,
            default_width=256, default_height=256)
        stage.start()
        thread = threading.Thread(target=stage.run, daemon=True)
        thread.start()
        ready = H3.unpack_message(done.recv())
        assert ready == {"type": "stage_ready", "from_stage": "image"}
        push = ctx.socket(zmq.PUSH)
        push.LINGER = 0
        push.connect(recv_ep)
        time.sleep(0.05)  # allow the abort SUB subscription to propagate

        def cleanup():
            if thread.is_alive():
                push.send(H3.pack_message({"type": "shutdown"}), zmq.NOBLOCK)
                thread.join(timeout=5)
            if thread.is_alive():
                stage.running = False
                thread.join(timeout=5)
            assert not thread.is_alive(), "stage did not shut down"
            for sock in (push, abort, done):
                sock.close(linger=0)
            ctx.term()
            stage.close()

        self.resources.append(cleanup)
        return stage, push, abort, done, thread

    def recv_complete(self, sock):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            message = H3.unpack_message(sock.recv())
            if message.get("type") == "complete":
                return message
        raise AssertionError("no complete message")

    def assert_no_complete(self, sock):
        sock.RCVTIMEO = 250
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            try:
                message = H3.unpack_message(sock.recv())
            except zmq.Again:
                break
            self.assertNotEqual(message.get("type"), "complete")
        sock.RCVTIMEO = 3000

    def test_ipc_complete_failure_recovery_and_shutdown(self):
        backend = StubBackend()
        stage, push, abort, done, thread = self.start_pair("ipc", backend)
        push.send(H3.pack_message(submit("ok", prompt="ok", seed=42)))
        complete = self.recv_complete(done)
        self.assertTrue(complete["success"])
        artifact = complete["result"]
        self.assertEqual(artifact["steps"], 6)
        self.assertEqual(artifact["bytes"], len(artifact["data"]))
        self.assertEqual(artifact["sha256"], hashlib.sha256(artifact["data"]).hexdigest())
        self.assertEqual(H3.png_dimensions(artifact["data"])[:2], (256, 256))

        push.send(H3.pack_message(submit("failure", prompt="fail")))
        failed = self.recv_complete(done)
        self.assertFalse(failed["success"])
        self.assertIn("injected", failed["error"])
        self.assertEqual(failed["result"], {})
        self.assert_no_complete(done)

        push.send(H3.pack_message(submit("recovered", prompt="recovered", seed=42)))
        recovered = self.recv_complete(done)
        self.assertTrue(recovered["success"])
        self.assertEqual(recovered["result"]["data"], artifact["data"])

        push.send(H3.pack_message({"type": "shutdown"}))
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertFalse(stage.running)
        self.assertGreaterEqual(backend.closed, 1)

    def test_tcp_abort_before_during_after_and_exact_recovery(self):
        backend = StubBackend()
        stage, push, abort, done, thread = self.start_pair("tcp", backend)

        # Reliable PUSH abort establishes the same pre-submit tombstone used by
        # the native dual-channel control plane.
        push.send(H3.pack_message({"type": "abort", "request_id": "before"}))
        push.send(H3.pack_message(submit("before", prompt="never generated")))
        time.sleep(0.1)
        self.assertEqual(backend.calls, [])
        self.assert_no_complete(done)

        push.send(H3.pack_message(submit("during", prompt="slow")))
        self.assertTrue(backend.started.wait(timeout=2))
        abort.send(H3.pack_message({"type": "abort", "request_id": "during"}))
        self.assertTrue(backend.aborted.wait(timeout=2))
        deadline = time.monotonic() + 2
        while stage.inflight and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(stage.inflight, set())
        self.assert_no_complete(done)

        push.send(H3.pack_message(submit("after", prompt="after", seed=9)))
        completed = self.recv_complete(done)
        self.assertTrue(completed["success"])
        abort.send(H3.pack_message({"type": "abort", "request_id": "after"}))
        time.sleep(0.1)
        self.assert_no_complete(done)

        push.send(H3.pack_message(submit("retry", prompt="retry", seed=9)))
        retry = self.recv_complete(done)
        self.assertTrue(retry["success"])
        self.assertEqual(retry["result"]["data"], completed["result"]["data"])

    def test_shutdown_aborts_active_work_without_late_output(self):
        backend = StubBackend()
        stage, push, abort, done, thread = self.start_pair("ipc", backend)
        push.send(H3.pack_message(submit("shutdown", prompt="shutdown")))
        self.assertTrue(backend.started.wait(timeout=2))
        push.send(H3.pack_message({"type": "shutdown"}))
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(backend.aborted.wait(timeout=1))
        self.assert_no_complete(done)


class ServiceDiscoveryTests(unittest.TestCase):
    def test_h3_is_an_optional_deployment_selected_image_stage(self):
        service = load_module(
            "umminfer_service_h3_test", REPO_ROOT / "python" / "umminfer_service.py")
        stage = {"name": "h3", "kind": "h3_image", "model": "models/h3", "gpu": 1,
                 "launcher": "python/umminfer_h3_image_stage.py"}
        service.validate_stage(stage, "test")
        config = {
            "run_dir": "run", "log_dir": "logs", "ipc_dir": "ipc",
            "binary": "umm-infer", "stage_binary_dir": "bin", "model": "qwen",
            "host": "127.0.0.1", "port": 43999,
            "native_stages": [
                {"name": "qwen38", "kind": "qwen38", "model": "models/qwen", "gpu": 0},
                stage,
            ],
        }
        supervisor = service.Supervisor(config)
        argv = supervisor.by_name["server"].argv
        self.assertEqual(argv[argv.index("--image-entry") + 1], "h3")
        self.assertEqual(argv[argv.index("--image-entry-endpoint") + 1], "ipc://ipc/h3")
        child = supervisor.by_name["h3"].argv
        self.assertEqual(child[1], "python/umminfer_h3_image_stage.py")
        self.assertIn("--coordinator", child)
        shipped = json.loads(
            (REPO_ROOT / "service" / "native-service.json").read_text(encoding="utf-8"))
        self.assertFalse(any(
            item.get("kind") == "h3_image"
            for item in shipped["native_stages"] + shipped["optional_stages"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
