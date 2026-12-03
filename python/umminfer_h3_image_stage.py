#!/usr/bin/env python3
"""Optional MiniMax-H3-Image external stage for the ummInfer control plane.

The transport and cancellation ownership are the same as the FLUX.2 external
stage: ZeroMQ + MessagePack carry ``stage_ready``, ``submit``, ``abort``,
``shutdown`` and final ``complete`` messages. The coordinator owns the public
abort terminal; this stage suppresses aborted work and every late artifact.

A real backend requires an explicitly supplied, already-downloaded local model
root. Loading always uses ``local_files_only=True``. Remote component locations
in ``modular_model_index.json`` are rebound to that root in a temporary symlink
overlay, so loading never needs to fetch weights or alter the model snapshot.
"""

from dataclasses import dataclass
import functools
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import random
import signal
import sys
import tempfile
import threading
import time

from umminfer_flux2_stage import (
    Flux2Result,
    Flux2Stage,
    MAX_IMAGE_ARTIFACT_BYTES,
    RequestAborted,
    decode_image_input,
    detect_model_revision,
    is_valid_png,
    pack_message,
    parse_size,
    png_dimensions,
    unpack_message,
)
from umminfer_hot_reload import (
    ReloadableLogicUnit,
    StageReloadParticipant,
    StageStateHolder,
    validate_state_request_entry,
)


H3_INFERENCE_STEPS = 6
# Diffusers pipelines disable classifier-free guidance at the neutral scale 1.
H3_CFG_FREE_GUIDANCE_SCALE = 1.0
H3_MAX_REFERENCES = 16


def h3_default_prompt_hook(state, request):
    """Resident identity prompt-prep hook.

    The P2 hot-reload seam replaces only this stateless logic unit. The
    ``StageStateHolder`` wrapping the backend (all H3 weights and pipelines)
    is never recreated.
    """
    return request


def validate_h3_logic_module(module):
    """Contract for an H3 hot-reload logic module: run_inference(state, request)."""
    validate_state_request_entry(module, "run_inference")


def move_tensors_to_device(value, device, torch):
    """Recursively move every torch tensor in an argument tree to ``device``.

    Used by the dual-GPU text-encoder forward wrapper: the H3 encoder step
    builds its inputs on the transformer GPU while the Qwen3-VL conditioner
    is resident on a second GPU.
    """
    is_tensor = getattr(torch, "is_tensor", None)
    if is_tensor is not None and is_tensor(value):
        return value.to(device)
    if is_tensor is None and hasattr(value, "to") and hasattr(value, "detach"):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_tensors_to_device(item, device, torch)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [move_tensors_to_device(item, device, torch) for item in value]
        return type(value)(moved)
    return value


def install_text_encoder_cross_device_forward(text_encoder, device, torch):
    """Wrap ``text_encoder.model.forward`` to forward inputs to its own GPU.

    Diffusers 0.43's ``get_qwen3vl_prompt_embeds`` calls the Qwen3-VL
    submodule directly with tensors on ``pipe._execution_device`` and reads
    ``hidden_states[50]``; the same helper moves that hidden state back to
    ``_execution_device``. In the dual-card topology ``_execution_device`` is
    the transformer GPU (see ``_pin_execution_device``), so this wrapper is
    the only cross-card hop for the large conditioner. Returns the original
    bound forward, or ``None`` for stub components without the surface.
    """
    model = getattr(text_encoder, "model", None)
    if model is None or not callable(getattr(model, "forward", None)):
        return None
    original_forward = model.forward

    @functools.wraps(original_forward)
    def cross_device_forward(*args, **kwargs):
        args = tuple(move_tensors_to_device(arg, device, torch) for arg in args)
        kwargs = {key: move_tensors_to_device(value, device, torch)
                  for key, value in kwargs.items()}
        return original_forward(*args, **kwargs)

    model.forward = cross_device_forward
    return original_forward


def extract_single_pipeline_image(output):
    """Return the one PIL image from every supported pipeline return shape.

    Real Diffusers 0.43 with ``output="images"`` returns the image list
    directly; contract stubs return a ``SimpleNamespace(images=[...])`` and
    some call shapes return a ``{"images": [...]}`` map.
    """
    if isinstance(output, (list, tuple)):
        images = list(output)
    elif isinstance(output, dict):
        images = output.get("images")
    else:
        images = getattr(output, "images", None)
    if not images or len(images) != 1:
        raise RuntimeError("H3 pipeline must return exactly one image")
    return images[0]


@dataclass(frozen=True)
class H3ImageRequest:
    prompt: str
    width: int
    height: int
    seed: int | None
    reference_bytes: tuple[bytes, ...] = ()
    reference_sha256: tuple[str, ...] = ()
    anchor_slot_index: int | None = None
    anchor_sha256: str | None = None
    steps: int = H3_INFERENCE_STEPS
    guidance_scale: float = H3_CFG_FREE_GUIDANCE_SCALE

    @property
    def image_bytes(self):
        """Compatibility with the shared stage's request/performance logging."""
        return self.reference_bytes[0] if self.reference_bytes else None


def _resolve_component_location(root, value, subfolder, component_name):
    """Bind one modular component to the explicit root without hub lookup."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("modular component pretrained_model_name_or_path must be nonempty")
    value = value.strip()
    candidate = Path(value)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError("modular component path escapes the supplied model root") from exc
        base = resolved
    else:
        local_candidate = (root / candidate).resolve()
        try:
            local_candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError("modular component path escapes the supplied model root") from exc
        if local_candidate.exists():
            base = local_candidate
        elif value in (".", "./"):
            base = root
        else:
            # Modular indexes commonly name the hub repository and put the
            # actual local location in `subfolder`. A component-named directory
            # is also accepted for indexes that omit that optional field.
            component_candidate = root / component_name
            base = (component_candidate if not subfolder
                    and component_candidate.is_dir() else root)

    final_path = base
    if subfolder is not None:
        if (not isinstance(subfolder, str) or not subfolder or
                Path(subfolder).is_absolute()):
            raise ValueError("modular component subfolder must be a relative path")
        final_path = (base / subfolder).resolve()
        try:
            final_path.relative_to(root)
        except ValueError as exc:
            raise ValueError("modular component subfolder escapes the model root") from exc
        if not final_path.is_dir():
            raise ValueError(f"local modular component is missing: {component_name}")
    elif not base.is_dir():
        raise ValueError(f"local modular component is missing: {component_name}")
    return base


def resolve_offline_model_index(model_root):
    """Return a modular index whose every model location is locally resolved.

    The input root and JSON are validated before Diffusers is imported. Only
    ``pretrained_model_name_or_path`` locations change; class names, dtypes,
    block definitions, subfolders and every other model setting retain their
    original values and ordering.
    """
    root = Path(model_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("--model must name an existing local model directory")
    index_path = root / "modular_model_index.json"
    if not index_path.is_file():
        raise ValueError("local model root is missing modular_model_index.json")
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read modular_model_index.json: {exc}") from exc
    if not isinstance(index, dict):
        raise ValueError("modular_model_index.json must contain a JSON object")

    def resolve(value, path):
        if isinstance(value, list):
            return [resolve(item, path + (str(index),)) for index, item in enumerate(value)]
        if not isinstance(value, dict):
            return value
        out = {key: resolve(item, path + (str(key),)) for key, item in value.items()}
        if "pretrained_model_name_or_path" in value:
            component_name = path[-1] if path else "root"
            out["pretrained_model_name_or_path"] = str(_resolve_component_location(
                root, value["pretrained_model_name_or_path"],
                value.get("subfolder"), component_name))
        return out

    return resolve(index, ())


class DiffusersH3ImageBackend:
    """Local-only MiniMaxH3ImageModularPipeline.

    Default single-GPU mode uses ComponentsManager automatic CPU offload.
    When ``text_encoder_gpu`` names a different device than ``gpu``, automatic
    offload is disabled and the 63 GB Qwen3-VL text encoder stays resident on
    its own card while the 62 GB transformer and VAE stay on the main card;
    a forward wrapper moves encoder inputs across cards and Diffusers moves
    ``hidden_states[50]`` back.
    """

    backend_name = "diffusers-h3-image"
    align = 16

    def __init__(self, model_path, gpu=0, model_id=None, revision=None, *,
                 text_encoder_gpu=None,
                 torch_module=None, diffusers_module=None, image_opener=None):
        self.model_path = str(Path(model_path).expanduser().resolve())
        self.gpu = int(gpu)
        self.text_encoder_gpu = (None if text_encoder_gpu is None
                                 else int(text_encoder_gpu))
        self.model_id = model_id or Path(self.model_path).name
        self.revision = detect_model_revision(self.model_path, revision)
        self.pipe = None
        self.components_manager = None
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._image_opener = image_opener
        self._overlay = None

    @property
    def dual_gpu_resident(self):
        return (self.text_encoder_gpu is not None
                and self.text_encoder_gpu != self.gpu)

    def _pin_execution_device(self, torch):
        """Make ``pipe._execution_device`` resolve to the transformer GPU.

        Diffusers derives ``_execution_device`` from the first registered
        nn.Module's device, and the modular index lists ``text_encoder``
        first. In dual-card mode that is the encoder card; the H3 encoder
        step and the VAE/denoise blocks all key off ``_execution_device``.
        Reorder the spec map so ``transformer`` (main card) is first.
        ponytail: instance-level spec order for diffusers 0.43; replace with
        an upstream execution-device override if one appears.
        """
        specs = getattr(self.pipe, "_component_specs", None)
        if not isinstance(specs, dict):
            return
        priority = ("transformer", "vae", "text_encoder")
        ordered = {name: specs[name] for name in priority if name in specs}
        ordered.update({name: spec for name, spec in specs.items()
                        if name not in ordered})
        self.pipe._component_specs = ordered

    def _place_dual_gpu_components(self, torch):
        encoder_device = torch.device(f"cuda:{self.text_encoder_gpu}")
        main_device = torch.device(f"cuda:{self.gpu}")
        text_encoder = getattr(self.pipe, "text_encoder", None)
        if text_encoder is not None:
            text_encoder.to(encoder_device)
            install_text_encoder_cross_device_forward(
                text_encoder, encoder_device, torch)
        for name in ("transformer", "vae"):
            component = getattr(self.pipe, name, None)
            if component is not None:
                component.to(main_device)
        self._pin_execution_device(torch)

    def load(self):
        if self.pipe is not None:
            return
        # Resolve and validate every component before importing ML packages.
        resolved_index = resolve_offline_model_index(self.model_path)
        if self._torch is None:
            import torch
            self._torch = torch
        if self._diffusers is None:
            import diffusers
            self._diffusers = diffusers
        torch = self._torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for diffusers H3 image backend")
        if self.gpu < 0 or self.gpu >= torch.cuda.device_count():
            raise RuntimeError(
                f"requested --gpu {self.gpu} out of range "
                f"(device_count={torch.cuda.device_count()})")
        if (self.text_encoder_gpu is not None and
                (self.text_encoder_gpu < 0
                 or self.text_encoder_gpu >= torch.cuda.device_count())):
            raise RuntimeError(
                f"requested --text-encoder-gpu {self.text_encoder_gpu} out of "
                f"range (device_count={torch.cuda.device_count()})")
        torch.cuda.set_device(self.gpu)

        pipeline_cls = getattr(
            self._diffusers, "MiniMaxH3ImageModularPipeline", None)
        manager_cls = getattr(self._diffusers, "ComponentsManager", None)
        if pipeline_cls is None or manager_cls is None:
            raise RuntimeError(
                "installed diffusers lacks MiniMaxH3ImageModularPipeline "
                "or ComponentsManager")

        # Keep the small symlink overlay alive for lazy component/offload loads.
        # It contains no weight copies and is removed by close().
        self._overlay = tempfile.TemporaryDirectory(prefix="umminfer-h3-offline-")
        overlay_root = Path(self._overlay.name)
        source_root = Path(self.model_path)
        for child in source_root.iterdir():
            if child.name != "modular_model_index.json":
                os.symlink(str(child), str(overlay_root / child.name),
                           target_is_directory=child.is_dir())
        (overlay_root / "modular_model_index.json").write_text(
            json.dumps(resolved_index, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")

        self.components_manager = manager_cls()
        if not self.dual_gpu_resident:
            # Single card: let ComponentsManager move components on demand.
            # Dual-card residency pins every component explicitly and must not
            # attach CPU-offload hooks that would move the pinned encoder.
            self.components_manager.enable_auto_cpu_offload()
        self.pipe = pipeline_cls.from_pretrained(
            str(overlay_root),
            torch_dtype=torch.bfloat16,
            components_manager=self.components_manager,
            local_files_only=True,
        )
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)
        # Diffusers 0.43 modular pipelines build the block/spec graph in
        # from_pretrained and load component weights only here. Contract stubs
        # without load_components keep the historical stub-only path.
        load_components = getattr(self.pipe, "load_components", None)
        if callable(load_components):
            load_components(dtype=torch.bfloat16, local_files_only=True)
        if self.dual_gpu_resident:
            self._place_dual_gpu_components(torch)

    def _open_image(self, raw):
        if self._image_opener is None:
            from PIL import Image
            self._image_opener = Image.open
        return self._image_opener(io.BytesIO(raw)).convert("RGB")

    def _wrap_transformer_abort(self, abort_flag, total_steps):
        """Poll ``abort_flag`` at each transformer forward (one per denoise step).

        Diffusers 0.43's modular H3 image loop exposes no step callback, so this
        is the real cooperative interruption point. Returns a restore callable,
        or None when the pipeline double has no callable transformer.forward.
        """
        transformer = getattr(self.pipe, "transformer", None)
        if transformer is None or not callable(getattr(transformer, "forward", None)):
            return None
        original_forward = transformer.forward
        calls = {"n": 0}

        # wraps is required: the real denoise block filters call kwargs with
        # inspect.signature(transformer.forward), and a bare (*args, **kwargs)
        # wrapper would hide the transformer's declared inputs.
        @functools.wraps(original_forward)
        def abort_forward(*args, **kwargs):
            if abort_flag.is_set():
                raise RequestAborted(
                    f"aborted at H3 denoising step {calls['n'] + 1}/{total_steps}")
            calls["n"] += 1
            return original_forward(*args, **kwargs)

        transformer.forward = abort_forward

        def restore():
            transformer.forward = original_forward

        return restore

    def generate(self, req: H3ImageRequest, abort_flag: threading.Event):
        if self.pipe is None:
            raise RuntimeError("H3 image backend is not loaded")
        if abort_flag.is_set():
            raise RequestAborted("aborted before H3 diffusion started")
        torch = self._torch
        started = time.perf_counter()
        seed = req.seed if req.seed is not None else random.randrange(2**31)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        # Decode every exact reference before entering the denoiser. Any image
        # decoding failure therefore becomes a failure terminal, never a partial
        # or silently substituted generation.
        references = [self._open_image(raw) for raw in req.reference_bytes]
        if abort_flag.is_set():
            raise RequestAborted("aborted while preparing H3 references")

        # Diffusers 0.43's modular H3 image loop has no step callback and does
        # not read pipe._interrupt (unknown kwargs are warned and ignored).
        # The transformer forward runs exactly once per denoise step, so wrap
        # it to make cooperative abort real; the hook is restored on exit.
        restore_abort_hook = self._wrap_transformer_abort(
            abort_flag, req.steps)

        kwargs = {
            "prompt": req.prompt,
            "width": req.width,
            "height": req.height,
            "num_inference_steps": H3_INFERENCE_STEPS,
            "guidance_scale": H3_CFG_FREE_GUIDANCE_SCALE,
            "generator": generator,
            # Diffusers 0.43 returns the image list directly for this selector;
            # extract_single_pipeline_image also accepts the stub .images form.
            "output": "images",
        }
        if references:
            # MiniMaxH3ImageBlocks selects image_conditioned on the singular
            # `image` input, which accepts one PIL image or an ordered list.
            # The plural `images` key is not a declared input in Diffusers 0.43
            # and is ignored by the modular pipeline.
            kwargs["image"] = (references[0] if len(references) == 1
                               else list(references))

        denoise_started = time.perf_counter()
        try:
            with torch.inference_mode():
                output = self.pipe(**kwargs)
            # Measure the pipeline call only; empty_cache below can synchronize
            # and release large cached blocks and must not inflate denoise_ms.
            denoise_ms = (time.perf_counter() - denoise_started) * 1000.0
        finally:
            if restore_abort_hook is not None:
                restore_abort_hook()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if abort_flag.is_set():
            raise RequestAborted("aborted after H3 diffusion completed")

        image = extract_single_pipeline_image(output)
        actual_w, actual_h = image.size
        if (int(actual_w), int(actual_h)) != (req.width, req.height):
            raise RuntimeError(
                f"H3 pipeline returned {actual_w}x{actual_h}, expected "
                f"{req.width}x{req.height}")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        png = buffer.getvalue()
        if not is_valid_png(png):
            raise RuntimeError("H3 pipeline produced invalid PNG bytes")
        dimensions = png_dimensions(png)
        if dimensions[:2] != (req.width, req.height):
            raise RuntimeError("encoded H3 PNG dimensions do not match the request")
        if len(png) > MAX_IMAGE_ARTIFACT_BYTES:
            raise RuntimeError(
                f"encoded PNG ({len(png)} bytes) exceeds "
                f"{MAX_IMAGE_ARTIFACT_BYTES} byte limit")
        return Flux2Result(
            png_bytes=png, width=req.width, height=req.height,
            steps=H3_INFERENCE_STEPS, seed=int(seed), model=self.model_id,
            revision=self.revision, backend=self.backend_name,
            elapsed_s=time.perf_counter() - started, denoise_ms=denoise_ms)

    def close(self):
        self.pipe = None
        self.components_manager = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
        if self._overlay is not None:
            self._overlay.cleanup()
            self._overlay = None


class H3ImageStage(Flux2Stage):
    """Single-request H3 stage with strict references and late-output suppression."""

    def __init__(self, name, recv_endpoint, coordinator_endpoint, abort_endpoint,
                 backend, default_width=1024, default_height=1024, perf_log=None):
        super().__init__(
            name, recv_endpoint, coordinator_endpoint, abort_endpoint, backend,
            default_width=default_width, default_height=default_height,
            default_steps=H3_INFERENCE_STEPS, max_steps=H3_INFERENCE_STEPS,
            default_guidance=H3_CFG_FREE_GUIDANCE_SCALE, perf_log=perf_log)
        # P2 state/logic split: the backend object owns the resident H3 weights
        # and pipelines and is wrapped once in the stable state holder.
        self.state_holder = StageStateHolder(
            weights=backend, device=getattr(backend, "gpu", None),
            metadata={"stage": name,
                      "backend": getattr(backend, "backend_name", "unknown")})
        self.reload_logic = ReloadableLogicUnit(
            name=f"{name}:prompt_hook",
            entry_symbol="run_inference",
            initial_handler=h3_default_prompt_hook,
            contract_validator=validate_h3_logic_module)
        self.reload_participant = StageReloadParticipant(
            name=name, logic_unit=self.reload_logic,
            state_holder=self.state_holder,
            drain_tick=self._pump_abort_frames)

    def _pump_abort_frames(self):
        """Drain every queued abort SUB frame without blocking.

        Used both by the poll loop and as the PREPARE drain tick, so abort
        delivery stays live while the control thread waits for a request to
        finish. Runs on the single ZMQ control thread.
        """
        if self.abort_socket is None:
            return
        try:
            import zmq
        except ImportError:  # pragma: no cover - transport is optional here
            return
        while True:
            try:
                msg = unpack_message(self.abort_socket.recv(zmq.NOBLOCK))
            except zmq.Again:
                return
            except Exception as exc:
                print(f"image stage discarded malformed abort: {exc}",
                      file=sys.stderr)
                return
            try:
                req_id = msg.get("request_id")
                if msg.get("type") != "abort" or not isinstance(req_id, str):
                    raise ValueError("invalid abort message")
                self.record_abort(req_id)
            except Exception as exc:
                print(f"image stage discarded malformed abort: {exc}",
                      file=sys.stderr)

    def process(self, message, abort_flag):
        # The drain barrier counts the whole request; a PREPARE waits for this
        # guard to leave before the commit swap window.
        with self.reload_participant.inference_guard():
            super().process(message, abort_flag)

    def handle_control_reload(self, msg):
        """Process one control_reload frame and emit its ack on the coordinator."""
        ack = self.reload_participant.handle_control_reload(msg)
        if self.coordinator_socket is not None:
            try:
                self.coordinator_socket.send(pack_message(ack))
            except Exception as exc:
                print(f"image stage control_reload ack send failed: {exc}",
                      file=sys.stderr)
        return ack

    def poll_events(self, timeout_ms=0):
        # Same receive loop as the shared Flux2Stage, plus the P2
        # control_reload branch. The shared transport module is outside this
        # workstream's file ownership, so the loop is overridden here.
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
            if len(self.pending) >= 128:
                return
            try:
                msg = unpack_message(self.recv_socket.recv())
                if not isinstance(msg, dict):
                    raise ValueError("control message must be a map")
                mtype = msg.get("type")
                if mtype == "control_reload":
                    self.handle_control_reload(msg)
                elif mtype == "shutdown":
                    self.running = False
                    for flag in list(self.abort_flags.values()):
                        flag.set()
                elif mtype == "abort":
                    req_id = msg.get("request_id")
                    if not isinstance(req_id, str):
                        raise ValueError("invalid abort message")
                    self.record_abort(req_id)
                elif mtype == "submit":
                    self.pending.append(msg)
                else:
                    print(f"image stage ignored message type {mtype!r}",
                          file=sys.stderr)
            except Exception as exc:
                print(f"image stage discarded malformed control message: {exc}",
                      file=sys.stderr)

    def parse_request(self, message):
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
        if inputs.get("output_format", "png") != "png":
            raise ValueError("image.output_format must be png")
        for key in ("audio", "audio_url", "video", "video_url"):
            if key in inputs:
                raise ValueError(f"image input does not accept wrong-modality {key}")
        if "anchor_crop" in inputs:
            raise ValueError("anchor_crop is only valid for native video I2V")

        width, height = parse_size(
            inputs.get("size"), self.default_width, self.default_height,
            align=getattr(self.backend, "align", 16))
        steps = inputs.get("steps", inputs.get(
            "num_inference_steps", H3_INFERENCE_STEPS))
        if (isinstance(steps, bool) or not isinstance(steps, int) or
                steps != H3_INFERENCE_STEPS):
            raise ValueError("H3 image steps are frozen at 6")
        if "steps" in inputs and "num_inference_steps" in inputs:
            if inputs["steps"] != inputs["num_inference_steps"]:
                raise ValueError("image steps aliases conflict")
        guidance = inputs.get("guidance_scale", inputs.get(
            "guidance", H3_CFG_FREE_GUIDANCE_SCALE))
        if (isinstance(guidance, bool) or
                not isinstance(guidance, (int, float)) or
                not math.isfinite(guidance) or
                float(guidance) != H3_CFG_FREE_GUIDANCE_SCALE):
            raise ValueError("H3 image guidance_scale is frozen at CFG-free 1.0")
        if "guidance_scale" in inputs and "guidance" in inputs:
            if inputs["guidance_scale"] != inputs["guidance"]:
                raise ValueError("image guidance aliases conflict")

        seed = inputs.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("image.seed must be an integer")
        if seed is not None and seed < 0:
            raise ValueError("image.seed must be a non-negative integer")

        has_image = "image" in inputs
        has_images = "images" in inputs
        if has_image and has_images:
            raise ValueError("image and images are mutually exclusive reference inputs")
        raw_references = []
        if has_image:
            raw_references = [inputs["image"]]
        elif has_images:
            if not isinstance(inputs["images"], (list, tuple)) or not inputs["images"]:
                raise ValueError("image.images must be a non-empty array")
            raw_references = list(inputs["images"])
        if len(raw_references) > H3_MAX_REFERENCES:
            raise ValueError("H3 image accepts at most 16 reference images")
        reference_bytes = tuple(decode_image_input(value) for value in raw_references)
        reference_hashes = tuple(hashlib.sha256(raw).hexdigest()
                                 for raw in reference_bytes)
        if len(set(reference_hashes)) != len(reference_hashes):
            raise ValueError("duplicate H3 reference image content is not allowed")

        explicit = inputs.get("anchor_explicit", False)
        if not isinstance(explicit, bool):
            raise ValueError("image.anchor_explicit must be boolean")
        has_anchor_metadata = any(
            key in inputs for key in ("anchor_slot_index", "anchor_sha256"))
        if has_anchor_metadata and not explicit:
            raise ValueError("image anchor metadata requires anchor_explicit=true")
        anchor_index = None
        anchor_hash = None
        if explicit:
            if not reference_bytes:
                raise ValueError("explicit image reference requires image bytes")
            anchor_index = inputs.get("anchor_slot_index")
            if (isinstance(anchor_index, bool) or not isinstance(anchor_index, int)
                    or anchor_index < 0):
                raise ValueError("image.anchor_slot_index must be a non-negative integer")
            anchor_hash = inputs.get("anchor_sha256")
            if not isinstance(anchor_hash, str) or anchor_hash != reference_hashes[0]:
                raise ValueError("image does not match anchor_sha256")

        request = H3ImageRequest(
            prompt=prompt.strip(), width=width, height=height, seed=seed,
            reference_bytes=reference_bytes, reference_sha256=reference_hashes,
            anchor_slot_index=anchor_index, anchor_sha256=anchor_hash)
        # Stateless prompt-prep logic seam; default handler is identity.
        return self.reload_logic.invoke(self.state_holder, request)

    def complete_artifact(self, request_id, res):
        message = super().complete_artifact(request_id, res)
        message["result"]["sha256"] = hashlib.sha256(res.png_bytes).hexdigest()
        message["result"]["bytes"] = len(res.png_bytes)
        return message

    def drain_outbox(self):
        """Drop a result if abort/shutdown won the race before the main send."""
        while True:
            try:
                item = self.outbox.get_nowait()
            except queue.Empty:
                return
            if not isinstance(item, dict):
                # _Finished is private to the shared transport; preserving its
                # original cleanup here avoids importing an implementation type.
                self.inflight.discard(item.request_id)
                self.abort_flags.pop(item.request_id, None)
                self.aborted.pop(item.request_id, None)
                continue
            request_id = item.get("request_id")
            if not self.running or request_id in self.aborted:
                continue
            self.emit(item)

    def close(self):
        close_backend = getattr(self.backend, "close", None)
        if close_backend is not None:
            close_backend()
        super().close()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="image")
    parser.add_argument("--recv", "--recv-endpoint", dest="recv", required=True)
    parser.add_argument("--coordinator", "--coordinator-endpoint",
                        dest="coordinator", required=True)
    parser.add_argument("--abort", "--abort-endpoint", dest="abort", required=True)
    parser.add_argument("--model", required=True,
                        help="Existing local MiniMax-H3-Image model root; never downloaded")
    parser.add_argument("--model-id", default="",
                        help="Human-readable model identifier for metadata")
    parser.add_argument("--revision", default="",
                        help="Pinned model revision (defaults to auto-detect or UNKNOWN)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--text-encoder-gpu", type=int, default=None,
        help="Optional second GPU for the resident Qwen3-VL text encoder. "
             "When set and different from --gpu, CPU auto-offload is disabled "
             "and transformer+VAE stay on --gpu.")
    parser.add_argument("--default-size", default="1024x1024")
    parser.add_argument("--perf-log", default=None)
    args = parser.parse_args(argv)

    default_width, default_height = parse_size(
        args.default_size, 1024, 1024,
        align=DiffusersH3ImageBackend.align)
    backend = DiffusersH3ImageBackend(
        model_path=args.model, gpu=args.gpu,
        model_id=args.model_id or None, revision=args.revision or None,
        text_encoder_gpu=args.text_encoder_gpu)
    stage = H3ImageStage(
        name=args.name, recv_endpoint=args.recv,
        coordinator_endpoint=args.coordinator, abort_endpoint=args.abort,
        backend=backend, default_width=default_width,
        default_height=default_height, perf_log=args.perf_log)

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
