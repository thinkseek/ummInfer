#!/usr/bin/env python3
"""Optional Inkling-2-Mini external VLM stage for the ummInfer control plane.

Speaks the same ZeroMQ + MessagePack VLM protocol as ``umminfer_mlx_stage.py``
and the native ``umm-native-stage-qwen38`` worker: ``stage_ready`` heartbeats,
``submit`` (``data.request.inputs.messages`` plus optional top-level
``image`` / ``images`` / ``image_url`` / ``image_urls``), per-token ``stream``
frames, and a terminal ``complete`` with text, token counts and finish reason.
Cooperative ``abort`` (both the SUB control channel and the PULL submit
channel) leaves tombstones and suppresses every late frame.

Three pluggable backends share one transport:

* ``transformers`` — strict local offline load of
  ``Inkling2LoopForConditionalGeneration`` (``model_type=inkling2_loop``,
  ``local_files_only=True``), ``TextIteratorStreamer`` true streaming and
  single/multi-image input.
* ``openai`` — thin SSE adapter for a local SGLang / vLLM / Ollama
  OpenAI-compatible server. The upstream host is restricted to loopback so a
  stage cannot send prompts or images to a remote endpoint.
* ``mlx`` — Apple Silicon path through ``mlx_vlm`` (with an ``mlx_lm``
  text-only fallback), local offline.

The stage is an optional replacement for the shipped ``qwen38`` VLM leg. It is
registered as ``kind="inkling2"`` in ``umminfer_service.STAGE_KINDS``; the
shipped service config keeps ``vlm_stage="qwen38"``.
"""

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import ipaddress
import io
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import urljoin, urlparse

from umminfer_flux2_stage import (
    MAX_INPUT_IMAGE_BYTES,
    RequestAborted,
    decode_data_url,
    decode_image_input,
    detect_model_revision,
    pack_message,
    unpack_message,
)
from umminfer_hot_reload import (
    ReloadableLogicUnit,
    StageReloadParticipant,
    StageStateHolder,
    validate_state_request_entry,
)

try:  # pyzmq is present on every deployment host; the guard keeps pure unit
    # tests importable on a machine without it.
    import zmq
except ImportError:  # pragma: no cover
    zmq = None


# An abort that arrives before its submit leaves a tombstone. The tombstone is
# removed when the submit arrives, or by this deadline if no submit follows.
ABORT_TOMBSTONE_TTL_S = 60.0

# Periodic stage_ready re-registration; a restarted gateway rebuilds its ready
# set from these frames without a stage restart.
READY_HEARTBEAT_S = 1.0

DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_TEMPERATURE = 0.0

# A submit may carry several images (the Inkling vision encoder accepts them);
# the bound matches the external H3 stage reference limit and keeps one
# request's decoded image work bounded.
MAX_IMAGES_PER_REQUEST = 16

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# OpenAI-compatible upstream allowlist. A stage process holds user prompts and
# images; it must never forward them to a non-local host. The literal name
# "localhost" is the standard loopback name; IP literals are accepted when
# ipaddress classifies them as loopback (e.g. ::1).
LOOPBACK_UPSTREAM_HOSTS = ("127.0.0.1", "localhost", "::1")


def host_is_loopback(host):
    if host in LOOPBACK_UPSTREAM_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class InklingEvent:
    """One backend output step. Text deltas and terminal usage metadata."""

    text: str = ""
    finish_reason: str | None = None
    generated_tokens: int | None = None
    prompt_tokens: int | None = None


@dataclass(frozen=True)
class InklingRequest:
    """Canonical, backend-independent request.

    ``messages`` use internal image parts ``{"type": "image", "ref": {...}}``
    where each ref is either ``{"bytes": <validated image bytes>}`` or
    ``{"url": "http(s)://..."}`` (the latter only the openai backend forwards).
    """

    messages: tuple
    image_refs: tuple
    max_tokens: int
    temperature: float
    stream: bool


def _as_nonneg_int(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def image_mime_type(raw):
    if raw.startswith(PNG_SIGNATURE):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    # decode_image_input already rejected anything that is not PNG/JPEG.
    return "application/octet-stream"


def image_ref_to_data_url(ref):
    raw = ref["bytes"]
    return (f"data:{image_mime_type(raw)};base64,"
            f"{base64.b64encode(raw).decode('ascii')}")


def normalize_image_value(value):
    """Normalize one wire image value to ``{"bytes": ...}`` or ``{"url": ...}``.

    Accepts exact MessagePack binary, a base64 ``data:`` URL (validated as
    PNG/JPEG and capped at 48 MiB by the shared decoder), or an http(s) URL
    kept as a reference for the openai backend. Local paths and other schemes
    are rejected.
    """
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": decode_image_input(value)}
    if isinstance(value, str):
        if value.startswith("data:"):
            return {"bytes": decode_data_url(value)}
        if value.startswith(("http://", "https://")):
            return {"url": value}
        raise ValueError(
            "image must be MessagePack binary, a base64 data: URL, "
            "or an http(s) URL")
    raise ValueError("image must be a string or MessagePack binary")


def _image_ref_from_part(part):
    """Extract an image ref from an ``image`` or ``image_url`` content part."""
    if "image_url" in part and part["image_url"] is not None:
        image_url = part["image_url"]
        if isinstance(image_url, dict):
            image_url = image_url.get("url")
        return normalize_image_value(image_url)
    if "image" in part and part["image"] is not None:
        return normalize_image_value(part["image"])
    if "url" in part and isinstance(part["url"], str):
        return normalize_image_value(part["url"])
    raise ValueError("image content part carries no image value")


def canonicalize_messages(messages):
    """Convert the wire ``messages`` array into the canonical internal tree."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty array")
    canonical = []
    image_refs = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be a map")
        role = message.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("message role must be a nonempty string")
        content = message.get("content")
        if isinstance(content, str):
            canonical.append(
                {"role": role, "content": [{"type": "text", "text": content}]})
            continue
        if not isinstance(content, list) or not content:
            raise ValueError(
                "message content must be a string or a nonempty part array")
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("content part must be a map")
            part_type = part.get("type")
            if part_type == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError("text content part requires a string text")
                parts.append({"type": "text", "text": text})
            elif part_type in ("image", "image_url"):
                ref = _image_ref_from_part(part)
                image_refs.append(ref)
                parts.append({"type": "image", "ref": ref})
            else:
                raise ValueError(
                    f"unsupported content part type {part_type!r}; "
                    "inkling2 stage supports text and image parts")
        canonical.append({"role": role, "content": parts})
    return tuple(canonical), tuple(image_refs)


def top_level_image_refs(inputs):
    """Collect the optional convenience ``inputs.image*`` attachments.

    These are appended to the final user turn after images embedded in
    ``messages``.
    """
    refs = []
    if inputs.get("image") is not None:
        refs.append(normalize_image_value(inputs["image"]))
    if inputs.get("images") is not None:
        values = inputs["images"]
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("inputs.images must be a nonempty array")
        refs.extend(normalize_image_value(value) for value in values)
    if inputs.get("image_url") is not None:
        refs.append(normalize_image_value(inputs["image_url"]))
    if inputs.get("image_urls") is not None:
        values = inputs["image_urls"]
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("inputs.image_urls must be a nonempty array")
        refs.extend(normalize_image_value(value) for value in values)
    return tuple(refs)


def attach_top_level_images(messages, refs):
    if not refs:
        return messages
    target = None
    for message in reversed(messages):
        if message["role"] == "user":
            target = message
            break
    if target is None:
        target = {"role": "user", "content": []}
        # The caller passes a fresh list; append in place and return it.
        messages.append(target)
    for ref in refs:
        target["content"].append({"type": "image", "ref": ref})
    return messages


def parse_submit(message):
    """Validate one submit frame and return an :class:`InklingRequest`."""
    data = message.get("data")
    if not isinstance(data, dict):
        raise ValueError("submit missing data map")
    request = data.get("request")
    if not isinstance(request, dict):
        raise ValueError("submit missing data.request map")
    inputs = request.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("submit missing inputs map")
    params = request.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("params must be a map")

    messages, embedded_refs = canonicalize_messages(inputs.get("messages"))
    extra_refs = top_level_image_refs(inputs)
    messages = attach_top_level_images(list(messages), extra_refs)
    image_refs = embedded_refs + extra_refs
    if len(image_refs) > MAX_IMAGES_PER_REQUEST:
        raise ValueError(
            f"at most {MAX_IMAGES_PER_REQUEST} images per request")

    max_tokens = params.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
        raise ValueError("max_new_tokens must be an integer")
    if not 1 <= max_tokens <= 2**31 - 1:
        raise ValueError("max_new_tokens is outside the supported range")

    temperature = params.get("temperature", DEFAULT_TEMPERATURE)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("temperature must be a number")
    temperature = float(temperature)
    if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature must be between 0 and 2")

    stream = params.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("stream must be a boolean")

    return InklingRequest(
        messages=messages, image_refs=image_refs, max_tokens=max_tokens,
        temperature=temperature, stream=stream)


def validate_loopback_upstream(url):
    """Accept only loopback http(s) upstream URLs for the openai backend."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("--upstream-url is required for --backend openai")
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError("upstream URL must use http or https")
    host = parsed.hostname or ""
    if not host_is_loopback(host):
        raise ValueError(
            "openai backend only allows loopback upstream hosts "
            f"{LOOPBACK_UPSTREAM_HOSTS} or loopback IP literals, got {host!r}")
    port = parsed.port
    if port is None or not 1 <= port <= 65535:
        raise ValueError("upstream URL must include an explicit port")
    return url.strip().rstrip("/")


class LoopbackRedirectHandler(urllib_request.HTTPRedirectHandler):
    """Follow redirects only when the new target is still a loopback host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlparse(urljoin(req.full_url, newurl))
        if target.scheme not in ("http", "https") or not host_is_loopback(
                target.hostname or ""):
            raise RuntimeError(
                f"refusing redirect from upstream to non-loopback host "
                f"{target.hostname!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def parse_openai_data(payload):
    """Parse one SSE ``data:`` payload into an :class:`InklingEvent`.

    Returns ``None`` for keep-alive comments, ``[DONE]`` and empty usage-only
    frames without metadata. Raises ``ValueError`` on a non-JSON data payload.
    """
    if payload is None:
        return None
    payload = payload.strip()
    if not payload or payload == "[DONE]":
        return None
    chunk = json.loads(payload)
    if not isinstance(chunk, dict):
        raise ValueError("upstream SSE payload must be a JSON object")

    text = ""
    finish_reason = None
    choices = chunk.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, dict):
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str):
                    text = content
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason:
                finish_reason = reason

    prompt_tokens = None
    generated_tokens = None
    usage = chunk.get("usage")
    if isinstance(usage, dict):
        prompt_tokens = _as_nonneg_int(usage.get("prompt_tokens"))
        generated_tokens = _as_nonneg_int(usage.get("completion_tokens"))

    if not text and finish_reason is None and prompt_tokens is None \
            and generated_tokens is None:
        return None
    return InklingEvent(
        text=text, finish_reason=finish_reason,
        generated_tokens=generated_tokens, prompt_tokens=prompt_tokens)


def openai_messages(messages):
    """Render the canonical tree as OpenAI Chat Completions messages."""
    rendered = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            rendered.append({"role": message["role"], "content": content})
            continue
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            else:
                ref = part["ref"]
                url = ref.get("url") or image_ref_to_data_url(ref)
                parts.append({"type": "image_url",
                              "image_url": {"url": url}})
        rendered.append({"role": message["role"], "content": parts})
    return rendered


def read_inkling_config(model_path):
    """Validate a local Inkling checkpoint before any ML import.

    Fail-closed: the directory must exist, contain ``config.json``, and declare
    ``model_type == "inkling2_loop"``. Returns the parsed config.
    """
    root = Path(model_path).expanduser()
    if not root.is_dir():
        raise ValueError(
            f"--model must name an existing local Inkling-2-Mini directory: {root}")
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError(f"local model root is missing config.json: {root}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("config.json must contain a JSON object")
    model_type = config.get("model_type")
    if model_type != "inkling2_loop":
        raise ValueError(
            f"this stage requires model_type 'inkling2_loop', "
            f"got {model_type!r} in {config_path}")
    return config


def processor_messages(messages, image_opener=None):
    """Build processor-ready messages and an ordered PIL image list.

    Shared by the transformers and mlx backends. Inline refs are decoded with
    PIL; URL refs are rejected here because local backends never fetch.
    """
    images = []
    rendered = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            rendered.append({"role": message["role"], "content": content})
            continue
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
                continue
            ref = part["ref"]
            if ref.get("url"):
                raise ValueError(
                    "local transformers/mlx backend requires inline image "
                    "bytes or a data: URL; http(s) image URLs are supported "
                    "only by --backend openai")
            if image_opener is None:
                from PIL import Image
                image_opener = Image.open
            image = image_opener(io.BytesIO(ref["bytes"])).convert("RGB")
            images.append(image)
            parts.append({"type": "image", "image": image})
        rendered.append({"role": message["role"], "content": parts})
    return rendered, images


class AbortStoppingCriteria:
    """Duck-typed generation stopping criteria driven by the abort flag."""

    def __init__(self, abort_flag):
        self.abort_flag = abort_flag

    def __call__(self, input_ids, scores, **kwargs):
        return self.abort_flag.is_set()


class InklingBackend:
    backend_name = "base"
    # Local backends always observe token counts. The OpenAI adapter talks to
    # arbitrary compatible servers that may omit usage; the C++ contract treats
    # counts as optional in that case.
    counts_optional = False

    def __init__(self, model_path=""):
        self.model_path = model_path
        self.model_id = Path(model_path).name if model_path else "inkling2"
        self.revision = "UNKNOWN"

    def load(self):
        raise NotImplementedError

    def stream(self, request, abort_flag):
        raise NotImplementedError

    def close(self):
        pass


class OpenAICompatibleBackend(InklingBackend):
    """Stream chat from a local OpenAI-compatible server over SSE."""

    backend_name = "openai-compatible"
    counts_optional = True
    # Per-read poll interval so an abort is observed within ~1 s even when the
    # upstream is silent; the constructor timeout stays the total deadline.
    READ_POLL_S = 1.0

    def __init__(self, upstream_url, model=None, timeout_s=120.0, urlopen=None,
                 allow_remote_image_urls=False):
        super().__init__("")
        self.upstream_url = validate_loopback_upstream(upstream_url)
        self.model = model or ""
        self.timeout_s = float(timeout_s)
        self.allow_remote_image_urls = bool(allow_remote_image_urls)
        # Injection seam for deterministic SSE contract tests.
        self._urlopen = urlopen
        # A private opener with an empty ProxyHandler ignores ambient
        # http(s)_proxy variables: the loopback allowlist must decide the
        # destination, not the host's proxy configuration. The redirect handler
        # re-checks every Location against the loopback policy.
        self._opener = urllib_request.build_opener(
            urllib_request.ProxyHandler({}), LoopbackRedirectHandler())
        self.model_id = self.model or urlparse(self.upstream_url).netloc

    def load(self):
        # The upstream may start after this stage; readiness only validates the
        # endpoint shape. Requests fail with a terminal error and recover.
        return None

    def _open(self, request):
        if self._urlopen is not None:
            return self._urlopen(request, timeout=self.READ_POLL_S)
        # The socket timeout is the short abort-poll interval; the idle
        # watchdog in stream() applies the configured upstream timeout.
        return self._opener.open(request, timeout=self.READ_POLL_S)

    def _check_image_url_policy(self, request):
        if self.allow_remote_image_urls:
            return
        for message in request.messages:
            content = message["content"]
            if not isinstance(content, list):
                continue
            for part in content:
                if part["type"] == "image" and part["ref"].get("url"):
                    raise RuntimeError(
                        "remote http(s) image URLs are disabled by default "
                        "for the openai backend; restart with "
                        "--allow-remote-image-urls to forward them to the "
                        "upstream server")

    def stream(self, request, abort_flag):
        self._check_image_url_policy(request)
        payload = {
            "model": self.model or "Inkling-2-Mini",
            "messages": openai_messages(request.messages),
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": True,
            # Ask SGLang/vLLM for usage in the final SSE chunk. Servers that
            # ignore this still produce a successful stream without counts.
            "stream_options": {"include_usage": True},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = urllib_request.Request(
            self.upstream_url + "/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Accept": "text/event-stream"})
        try:
            response = self._open(http_request)
        except urllib_error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:500]
            except OSError:
                pass
            raise RuntimeError(
                f"openai upstream HTTP {exc.code}: {detail}") from exc
        except (urllib_error.URLError, OSError) as exc:
            raise RuntimeError(f"openai upstream unreachable: {exc}") from exc

        last_activity = time.monotonic()
        try:
            with response:
                while True:
                    if abort_flag is not None and abort_flag.is_set():
                        raise RequestAborted(
                            "aborted while reading openai SSE stream")
                    try:
                        # readline uses the short poll timeout; the loop turns a
                        # silent upstream into an abort-responsive wait and the
                        # idle watchdog preserves the configured timeout.
                        raw_line = response.readline()
                    except (socket.timeout, TimeoutError):
                        if time.monotonic() - last_activity > self.timeout_s:
                            raise RuntimeError(
                                f"openai upstream idle for {self.timeout_s:.0f}s")
                        continue
                    if not raw_line:
                        break
                    last_activity = time.monotonic()
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    event = parse_openai_data(line[len("data:"):].strip())
                    if event is not None:
                        yield event
        except RequestAborted:
            raise
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"openai SSE stream failed: {exc}") from exc


class TransformersInklingBackend(InklingBackend):
    """Local offline Inkling2LoopForConditionalGeneration with true streaming."""

    backend_name = "transformers-inkling2"

    def __init__(self, model_path, gpu=0, model_id=None,
                 torch_module=None, transformers_module=None,
                 streamer_cls=None, image_opener=None):
        super().__init__(model_path)
        self.model_path = str(Path(model_path).expanduser().resolve())
        self.gpu = int(gpu)
        self.model_id = model_id or Path(self.model_path).name
        self.revision = detect_model_revision(self.model_path)
        self._torch = torch_module
        self._transformers = transformers_module
        self._streamer_cls = streamer_cls
        self._image_opener = image_opener
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return
        # Config fail-closed check happens before any ML package import.
        read_inkling_config(self.model_path)
        if self._torch is None:
            import torch
            self._torch = torch
        torch = self._torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available for the transformers Inkling2 backend")
        if self.gpu < 0 or self.gpu >= torch.cuda.device_count():
            raise RuntimeError(
                f"requested --gpu {self.gpu} out of range "
                f"(device_count={torch.cuda.device_count()})")
        torch.cuda.set_device(self.gpu)

        if self._transformers is None:
            import transformers
            self._transformers = transformers
        transformers_module = self._transformers

        # Strict offline: the checkpoint is local and no hub fetch is allowed.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        processor_cls = getattr(transformers_module, "AutoProcessor", None)
        model_cls = (getattr(transformers_module,
                             "AutoModelForImageTextToText", None)
                     or getattr(transformers_module, "AutoModelForCausalLM", None))
        if processor_cls is None or model_cls is None:
            raise RuntimeError(
                "installed transformers lacks AutoProcessor / "
                "AutoModelForImageTextToText; Inkling-2-Mini needs "
                "transformers>=5.24 with the inkling2_loop architecture")

        self.processor = processor_cls.from_pretrained(
            self.model_path, local_files_only=True)
        dtype = getattr(torch, "bfloat16", None)
        self.model = model_cls.from_pretrained(
            self.model_path, local_files_only=True, torch_dtype=dtype,
            device_map={"": f"cuda:{self.gpu}"})
        if callable(getattr(self.model, "eval", None)):
            self.model.eval()

    def _build_inputs(self, request):
        messages, images = processor_messages(
            request.messages, self._image_opener)
        processor = self.processor
        try:
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        except TypeError:
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                images=images)
        if not isinstance(prompt, str) or not prompt:
            raise RuntimeError("Inkling chat template produced an empty prompt")
        inputs = processor(text=prompt, images=images or None,
                           return_tensors="pt")
        input_ids = inputs["input_ids"] if hasattr(inputs, "__getitem__") \
            else inputs.input_ids
        prompt_tokens = int(input_ids.shape[1])
        device = f"cuda:{self.gpu}" if self._torch.cuda.is_available() else "cpu"
        moved = {}
        for key, value in inputs.items():
            moved[key] = value.to(device) if hasattr(value, "to") else value
        return moved, prompt_tokens

    @staticmethod
    def _usage_from_output(output, prompt_tokens, max_tokens, tokenizer):
        sequences = getattr(output, "sequences", None)
        if sequences is None and isinstance(output, dict):
            sequences = output.get("sequences")
        if sequences is None and hasattr(output, "shape"):
            sequences = output
        if sequences is None:
            return None, "stop"
        sequence = sequences[0]
        generated = int(sequence.shape[0]) - prompt_tokens
        generated = max(generated, 0)
        eos = getattr(tokenizer, "eos_token_id", None)
        eos_ids = set()
        if isinstance(eos, bool):
            pass
        elif isinstance(eos, int):
            eos_ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            eos_ids.update(int(item) for item in eos if isinstance(item, int))
        last_token = sequence[-1]
        last = int(last_token.item()) if hasattr(last_token, "item") \
            else int(last_token)
        if last in eos_ids:
            finish = "stop"
        elif generated >= max_tokens:
            finish = "length"
        else:
            finish = "stop"
        return generated, finish

    def stream(self, request, abort_flag):
        if self.model is None or self.processor is None:
            raise RuntimeError("Inkling transformers backend is not loaded")
        inputs, prompt_tokens = self._build_inputs(request)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)

        streamer_cls = self._streamer_cls
        if streamer_cls is None:
            from transformers import TextIteratorStreamer
            streamer_cls = TextIteratorStreamer
        streamer = streamer_cls(
            tokenizer, skip_prompt=True, skip_special_tokens=True)

        criteria = AbortStoppingCriteria(abort_flag)
        try:
            from transformers import StoppingCriteriaList
            stopping_criteria = StoppingCriteriaList([criteria])
        except ImportError:  # pragma: no cover
            stopping_criteria = criteria

        generate_kwargs = {
            "max_new_tokens": request.max_tokens,
            "streamer": streamer,
            "stopping_criteria": stopping_criteria,
            "pad_token_id": getattr(tokenizer, "eos_token_id", None),
        }
        if request.temperature > 0.0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = request.temperature
        else:
            generate_kwargs["do_sample"] = False

        holder = {}

        def run_generate():
            try:
                holder["output"] = self.model.generate(**inputs, **generate_kwargs)
            except Exception as exc:  # surfaced after the stream drains
                holder["error"] = exc

        worker = threading.Thread(
            target=run_generate, name="inkling-transformers-generate",
            daemon=True)
        worker.start()
        try:
            for chunk in streamer:
                if abort_flag.is_set():
                    raise RequestAborted(
                        "aborted during Inkling token generation")
                if isinstance(chunk, str) and chunk:
                    yield InklingEvent(text=chunk)
            worker.join(timeout=30)
            if worker.is_alive():
                # A wedged generate thread must not be silently followed by
                # another request driving the same resident model.
                raise RuntimeError(
                    "Inkling generate worker did not finish after the stream")
            if "error" in holder:
                raise RuntimeError(
                    f"Inkling generate failed: {holder['error']}") from holder["error"]
            generated, finish = self._usage_from_output(
                holder.get("output"), prompt_tokens, request.max_tokens,
                tokenizer)
            yield InklingEvent(
                finish_reason=finish, generated_tokens=generated,
                prompt_tokens=prompt_tokens)
        finally:
            # The stopping criteria makes generate return at the next token
            # boundary; this join only reaps the worker.
            worker.join(timeout=5)

    def close(self):
        self.model = None
        self.processor = None
        if self._torch is not None and getattr(self._torch, "cuda", None) \
                is not None and self._torch.cuda.is_available():
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass


class MLXInklingBackend(InklingBackend):
    """Apple Silicon local offline inference through mlx_vlm (mlx_lm fallback)."""

    backend_name = "mlx-vlm"

    def __init__(self, model_path, vlm_module=None):
        super().__init__(model_path)
        self.model_path = str(Path(model_path).expanduser())
        self._vlm = vlm_module
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return
        read_inkling_config(self.model_path)
        vlm = self._vlm
        if vlm is None:
            try:
                import mlx_vlm as vlm
            except ImportError as exc:
                raise RuntimeError(
                    "mlx backend requires the mlx-vlm package on Apple "
                    "Silicon (pip install mlx-vlm)") from exc
        self._vlm = vlm
        self.model, self.processor = vlm.load(self.model_path)

    def stream(self, request, abort_flag):
        if self.model is None:
            raise RuntimeError("Inkling MLX backend is not loaded")
        messages, images = processor_messages(request.messages)
        vlm = self._vlm
        prompt = None
        try:
            from mlx_vlm.prompt_utils import apply_chat_template as mlx_apply
            config = getattr(self.processor, "config", None) or {}
            prompt = mlx_apply(
                self.processor, config, messages, num_images=len(images))
        except Exception:
            prompt = None
        if not isinstance(prompt, str) or not prompt:
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)

        kwargs = {"max_tokens": request.max_tokens,
                  "temp": request.temperature}
        try:
            responses = vlm.stream_generate(
                self.model, self.processor, prompt,
                image=images or None, **kwargs)
        except TypeError:
            # Older mlx-vlm signatures take images positionally or no image kw.
            responses = vlm.stream_generate(
                self.model, self.processor, prompt, images or None, **kwargs)

        for response in responses:
            if abort_flag.is_set():
                raise RequestAborted("aborted during MLX Inkling generation")
            delta = getattr(response, "text", "")
            if isinstance(delta, str) and delta:
                yield InklingEvent(text=delta)
            finish = getattr(response, "finish_reason", None)
            if isinstance(finish, str) and finish:
                yield InklingEvent(
                    finish_reason=finish,
                    generated_tokens=_as_nonneg_int(
                        getattr(response, "generation_tokens", None)),
                    prompt_tokens=_as_nonneg_int(
                        getattr(response, "prompt_tokens", None)))
                return


def build_backend(args):
    """Select the backend from ``--backend`` and the supplied endpoints."""
    allow_remote_images = getattr(args, "allow_remote_image_urls", False)
    if args.backend == "openai":
        if not args.upstream_url:
            raise SystemExit("--upstream-url is required with --backend openai")
        model = args.upstream_model or (
            Path(args.model).name if args.model else "")
        return OpenAICompatibleBackend(
            args.upstream_url, model=model,
            timeout_s=args.upstream_timeout,
            allow_remote_image_urls=allow_remote_images)
    if args.backend == "mlx":
        if not args.model:
            raise SystemExit("--model is required with --backend mlx")
        return MLXInklingBackend(args.model)
    if args.backend == "transformers":
        if not args.model:
            raise SystemExit("--model is required with --backend transformers")
        return TransformersInklingBackend(args.model, gpu=args.gpu)

    # auto: an explicit upstream means the OpenAI adapter; on Apple Silicon with
    # mlx-vlm installed use MLX; otherwise the local transformers path.
    if args.upstream_url:
        model = args.upstream_model or (
            Path(args.model).name if args.model else "")
        return OpenAICompatibleBackend(
            args.upstream_url, model=model,
            timeout_s=args.upstream_timeout,
            allow_remote_image_urls=allow_remote_images)
    if sys.platform == "darwin":
        try:
            import mlx_vlm  # noqa: F401
        except ImportError:
            pass
        else:
            if not args.model:
                raise SystemExit("--model is required for the mlx backend")
            return MLXInklingBackend(args.model)
    if not args.model:
        raise SystemExit("--model is required for the transformers backend")
    return TransformersInklingBackend(args.model, gpu=args.gpu)


class _Finished:
    """Control-thread marker that a request thread left the pool."""

    __slots__ = ("request_id",)

    def __init__(self, request_id):
        self.request_id = request_id


def inkling_default_prompt_hook(state, request):
    """Resident identity prompt-prep hook for the P2 reload seam."""
    return request


def validate_inkling_logic_module(module):
    """Contract for an Inkling2 hot-reload logic module: run_inference(state, request)."""
    validate_state_request_entry(module, "run_inference")


class Inkling2Stage:
    """Persistent Inkling-2-Mini VLM stage speaking ummInfer ZMQ/msgpack."""

    def __init__(self, name, recv_endpoint, coordinator_endpoint, abort_endpoint,
                 backend, perf_log=None, heartbeat_s=READY_HEARTBEAT_S):
        self.name = name
        self.recv_endpoint = recv_endpoint
        self.coordinator_endpoint = coordinator_endpoint
        self.abort_endpoint = abort_endpoint
        self.backend = backend
        self.perf_log = perf_log
        self.heartbeat_s = float(heartbeat_s)
        self.perf_sink = None
        self.perf_lock = threading.Lock()

        self.context = None
        self.recv_socket = None
        self.coordinator_socket = None
        self.abort_socket = None
        self.poller = None
        self.pending = deque()
        # request id -> tombstone deadline. See ABORT_TOMBSTONE_TTL_S.
        self.aborted = {}
        # Request threads never touch a ZeroMQ socket. They queue frames, and
        # the one control thread owns recv, abort and coordinator send.
        self.outbox = queue.Queue()
        self.abort_flags = {}
        self.inflight = set()
        self.local = threading.local()
        self.running = True
        # P2 state/logic split: the backend owns the resident VLM weights and
        # streams; the holder is stable across every logic reload.
        self.state_holder = StageStateHolder(
            weights=backend, device=getattr(backend, "gpu", None),
            metadata={"stage": name,
                      "backend": getattr(backend, "backend_name", "unknown")})
        self.reload_logic = ReloadableLogicUnit(
            name=f"{name}:prompt_hook",
            entry_symbol="run_inference",
            initial_handler=inkling_default_prompt_hook,
            contract_validator=validate_inkling_logic_module)
        self.reload_participant = StageReloadParticipant(
            name=name, logic_unit=self.reload_logic,
            state_holder=self.state_holder,
            drain_tick=self._pump_abort_frames)

    def _pump_abort_frames(self):
        """Drain every queued abort SUB frame without blocking.

        Shared by the poll loop and the PREPARE drain tick so abort delivery
        stays live while the control thread waits for an active stream. Runs
        on the single ZMQ control thread.
        """
        if self.abort_socket is None or zmq is None:
            return
        while True:
            try:
                message = unpack_message(
                    self.abort_socket.recv(zmq.NOBLOCK))
            except zmq.Again:
                return
            except Exception as exc:
                print(f"inkling2 stage discarded malformed abort: {exc}",
                      file=sys.stderr)
                return
            try:
                request_id = message["request_id"]
                if message.get("type") != "abort" or \
                        not isinstance(request_id, str):
                    raise ValueError("invalid abort message")
                self.record_abort(request_id)
            except Exception as exc:
                print(f"inkling2 stage discarded malformed abort: {exc}",
                      file=sys.stderr)

    def write_perf(self, record):
        """Append one JSON line. Measurement must never stop a request."""
        if self.perf_log is None:
            return
        try:
            with self.perf_lock:
                if self.perf_sink is None:
                    Path(self.perf_log).parent.mkdir(parents=True, exist_ok=True)
                    self.perf_sink = open(self.perf_log, "a", encoding="utf-8")
                self.perf_sink.write(json.dumps(record, sort_keys=True) + "\n")
                self.perf_sink.flush()
        except OSError as exc:
            print(f"inkling2 stage perf log write failed: {exc}", file=sys.stderr)

    def start(self):
        started = time.perf_counter()
        self.backend.load()
        self.write_perf({
            "event": "load", "stage": self.name,
            "backend": getattr(self.backend, "backend_name", "unknown"),
            "model": getattr(self.backend, "model_id", "UNKNOWN"),
            "revision": getattr(self.backend, "revision", "UNKNOWN"),
            "seconds": round(time.perf_counter() - started, 3)})
        if not self.running:
            return
        if zmq is None:
            raise RuntimeError("pyzmq is required to run the Inkling2 stage")
        self.context = zmq.Context()
        self.recv_socket = self.context.socket(zmq.PULL)
        self.recv_socket.RCVHWM = 128
        self.recv_socket.LINGER = 0
        self.recv_socket.bind(self.recv_endpoint)
        self.coordinator_socket = self.context.socket(zmq.PUSH)
        self.coordinator_socket.SNDHWM = 128
        self.coordinator_socket.SNDTIMEO = 1000
        self.coordinator_socket.LINGER = 0
        self.coordinator_socket.connect(self.coordinator_endpoint)
        self.abort_socket = self.context.socket(zmq.SUB)
        self.abort_socket.RCVHWM = 128
        self.abort_socket.LINGER = 0
        self.abort_socket.connect(self.abort_endpoint)
        self.abort_socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.poller = zmq.Poller()
        self.poller.register(self.recv_socket, zmq.POLLIN)
        self.poller.register(self.abort_socket, zmq.POLLIN)
        self.announce_ready()
        print(
            f"Inkling2 stage {self.name} ready "
            f"backend={getattr(self.backend, 'backend_name', '?')} "
            f"model={getattr(self.backend, 'model_id', 'UNKNOWN')}",
            flush=True)

    def close(self):
        self.running = False
        for flag in list(self.abort_flags.values()):
            flag.set()
        sink = self.perf_sink
        self.perf_sink = None
        if sink is not None:
            sink.close()
        sockets = (self.recv_socket, self.coordinator_socket, self.abort_socket)
        self.recv_socket = self.coordinator_socket = self.abort_socket = None
        context = self.context
        self.context = None
        for socket in sockets:
            if socket is not None:
                socket.close(linger=0)
        if context is not None:
            context.term()
        close_backend = getattr(self.backend, "close", None)
        if callable(close_backend):
            try:
                close_backend()
            except Exception as exc:  # cleanup must not mask shutdown
                print(f"inkling2 backend close failed: {exc}", file=sys.stderr)

    def emit(self, message):
        if getattr(self.local, "pool_thread", False):
            self.outbox.put(message)
            return
        self.coordinator_socket.send(pack_message(message))

    def announce_ready(self):
        """Re-register without blocking the loop; the heartbeat retries."""
        if self.coordinator_socket is None or zmq is None:
            return
        try:
            self.coordinator_socket.send(
                pack_message({"type": "stage_ready", "from_stage": self.name}),
                zmq.NOBLOCK)
        except zmq.Again:
            pass

    def handle_control_reload(self, msg):
        """Process one control_reload frame and emit its ack on the coordinator."""
        ack = self.reload_participant.handle_control_reload(msg)
        if self.coordinator_socket is not None:
            try:
                self.coordinator_socket.send(pack_message(ack))
            except Exception as exc:
                print(f"inkling2 stage control_reload ack send failed: {exc}",
                      file=sys.stderr)
        return ack

    def complete_message(self, request_id, success, text="", error=None,
                         generated_tokens=None, finish_reason=None,
                         prompt_tokens=None):
        result = {"text": text}
        # prompt_tokens is only present when the backend observed it.
        if prompt_tokens is not None:
            result["prompt_tokens"] = prompt_tokens
        if generated_tokens is not None:
            # generated_token_count is the C++ Coordinator/HTTP contract read
            # by openai_helpers.cpp and realtime_api.cpp; generated_tokens is
            # the task-facing alias for the same count.
            result["generated_token_count"] = generated_tokens
            result["generated_tokens"] = generated_tokens
        if finish_reason is not None:
            result["finish_reason"] = finish_reason
        return {"type": "complete", "request_id": request_id,
                "from_stage": self.name, "success": success,
                "result": result, "error": error}

    def complete(self, request_id, success, text="", error=None,
                 generated_tokens=None, finish_reason=None,
                 prompt_tokens=None):
        self.emit(self.complete_message(
            request_id, success, text=text, error=error,
            generated_tokens=generated_tokens, finish_reason=finish_reason,
            prompt_tokens=prompt_tokens))

    def receive(self, socket):
        return unpack_message(socket.recv())

    def poll_events(self, timeout_ms=0):
        # Request threads never touch ZeroMQ. The control thread polls and
        # delivers cancellation through the request's own flag.
        if getattr(self.local, "pool_thread", False):
            return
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
                message = self.receive(self.recv_socket)
                if not isinstance(message, dict):
                    raise ValueError("control message must be a map")
                message_type = message.get("type")
                if message_type == "shutdown":
                    self.running = False
                    for flag in list(self.abort_flags.values()):
                        flag.set()
                elif message_type == "abort":
                    request_id = message["request_id"]
                    if not isinstance(request_id, str):
                        raise ValueError("invalid abort message")
                    self.record_abort(request_id)
                elif message_type == "submit":
                    self.pending.append(message)
                    if self.perf_log is not None:
                        request_id = message.get("request_id")
                        if isinstance(request_id, str) and request_id:
                            self.write_perf({"event": "queue_enqueue",
                                              "request_id": request_id})
                elif message_type == "control_reload":
                    self.handle_control_reload(message)
                else:
                    print(f"inkling2 stage ignored message type "
                          f"{message_type!r}", file=sys.stderr)
            except Exception as exc:
                print(f"inkling2 stage discarded malformed control "
                      f"message: {exc}", file=sys.stderr)

    def expire_aborts(self):
        now = time.monotonic()
        for request_id in [key for key, deadline in self.aborted.items()
                           if deadline <= now]:
            del self.aborted[request_id]

    def record_abort(self, request_id):
        """Cancel a queued submit at once and tombstone a later submit."""
        self.expire_aborts()
        flag = self.abort_flags.get(request_id)
        if flag is not None:
            flag.set()
        removed = any(message.get("request_id") == request_id
                      for message in self.pending)
        self.pending = deque(message for message in self.pending
                              if message.get("request_id") != request_id)
        self.aborted[request_id] = time.monotonic() + ABORT_TOMBSTONE_TTL_S
        self.write_perf({"event": "abort", "request_id": request_id,
                         "removed_pending": removed,
                         "in_flight": flag is not None})

    def consume_abort(self, request_id):
        if getattr(self.local, "pool_thread", False):
            flag = getattr(self.local, "abort_flag", None)
            return flag is not None and flag.is_set()
        self.expire_aborts()
        return self.aborted.pop(request_id, None) is not None

    def process(self, message):
        request_id = message.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            print("inkling2 stage discarded submit without a request id",
                  file=sys.stderr)
            return
        if self.consume_abort(request_id):
            return
        stream_iter = None
        try:
            request = parse_submit(message)
            # Stateless prompt-prep logic seam; default handler is identity.
            request = self.reload_logic.invoke(self.state_holder, request)
            self.write_perf({
                "event": "request_start", "request_id": request_id,
                "images": len(request.image_refs),
                "max_new_tokens": request.max_tokens,
                "temperature": request.temperature, "stream": request.stream})
            started = time.perf_counter()
            first_token_at = None
            parts = []
            finish_reason = None
            generated_tokens = None
            prompt_tokens = None
            abort_flag = getattr(self.local, "abort_flag", None)
            stream_iter = self.backend.stream(request, abort_flag)
            while True:
                try:
                    event = next(stream_iter)
                except StopIteration:
                    break
                self.poll_events()
                if self.consume_abort(request_id) or not self.running:
                    return
                if event.text:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    parts.append(event.text)
                    if request.stream:
                        self.emit({"type": "stream", "request_id": request_id,
                                   "from_stage": self.name,
                                   "chunk": {"text": event.text}})
                if event.finish_reason is not None:
                    finish_reason = event.finish_reason
                count = event.generated_tokens
                if isinstance(count, int) and not isinstance(count, bool):
                    generated_tokens = count
                prompt_count = event.prompt_tokens
                if isinstance(prompt_count, int) \
                        and not isinstance(prompt_count, bool):
                    prompt_tokens = prompt_count
            self.poll_events()
            if self.consume_abort(request_id) or not self.running:
                return
            if generated_tokens is None and not getattr(
                    self.backend, "counts_optional", False):
                raise RuntimeError("backend did not report generated_tokens")
            finish_reason = finish_reason or "stop"
            self.write_perf({
                "event": "request", "request_id": request_id,
                "stream": request.stream,
                "ttft_seconds": (None if first_token_at is None
                                 else round(first_token_at - started, 3)),
                "total_seconds": round(time.perf_counter() - started, 3),
                "generation_tokens": generated_tokens,
                "prompt_tokens": prompt_tokens,
                "finish_reason": finish_reason,
                "images": len(request.image_refs)})
            self.complete(request_id, True, "".join(parts),
                          generated_tokens=generated_tokens,
                          finish_reason=finish_reason,
                          prompt_tokens=prompt_tokens)
        except RequestAborted as exc:
            self.write_perf({"event": "aborted", "request_id": request_id,
                             "reason": str(exc)})
            print(f"inkling2 request {request_id} aborted: {exc}",
                  file=sys.stderr, flush=True)
        except Exception as exc:
            self.poll_events()
            if self.consume_abort(request_id) or not self.running:
                return
            error = str(exc) or type(exc).__name__
            self.write_perf({"event": "error", "request_id": request_id,
                             "error": error})
            print(f"inkling2 request {request_id} failed: {error}",
                  file=sys.stderr)
            self.complete(request_id, False, error=error)
        finally:
            if stream_iter is not None and hasattr(stream_iter, "close"):
                try:
                    stream_iter.close()
                except Exception:
                    pass

    def dispatch(self, pool):
        """Move queued submits to request threads, one at a time."""
        while self.pending and len(self.inflight) < 1:
            message = self.pending.popleft()
            request_id = message.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                print("inkling2 stage discarded submit without a request id",
                      file=sys.stderr)
                continue
            # A tombstone means the cancel arrived before the submit.
            if self.consume_abort(request_id):
                continue
            flag = threading.Event()
            self.abort_flags[request_id] = flag
            self.inflight.add(request_id)
            pool.submit(self.process_pool_request, message, flag)

    def process_pool_request(self, message, flag):
        """One request thread. It reuses process() with ZeroMQ disabled."""
        self.local.pool_thread = True
        self.local.abort_flag = flag
        try:
            # Drain barrier covers the whole backend stream; PREPARE waits
            # for this guard to leave before the commit swap.
            with self.reload_participant.inference_guard():
                self.process(message)
        finally:
            self.local.pool_thread = False
            self.local.abort_flag = None
            self.outbox.put(_Finished(message.get("request_id")))

    def drain_outbox(self):
        """Forward frames queued by request threads from the control thread.

        Frames for an aborted request or a stopped stage are dropped here so a
        frame already queued cannot become a late stream/complete output.
        """
        while True:
            try:
                item = self.outbox.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, _Finished):
                self.inflight.discard(item.request_id)
                self.abort_flags.pop(item.request_id, None)
                # The request thread is gone; release the tombstone here instead
                # of waiting for the TTL.
                self.aborted.pop(item.request_id, None)
                continue
            request_id = item.get("request_id")
            if not self.running or request_id in self.aborted:
                continue
            self.emit(item)

    def run(self):
        # The control thread owns every socket. The single request thread
        # generates and queues frames; the model is a single resident copy.
        pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"{self.name}-request")
        next_ready = time.monotonic() + self.heartbeat_s
        try:
            while self.running:
                self.poll_events(5 if self.inflight else 100)
                self.dispatch(pool)
                self.drain_outbox()
                now = time.monotonic()
                if now >= next_ready:
                    next_ready = now + self.heartbeat_s
                    self.announce_ready()
        finally:
            self.running = False
            for flag in list(self.abort_flags.values()):
                flag.set()
            pool.shutdown(wait=True)
            self.drain_outbox()
            self.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--recv", "--recv-endpoint", dest="recv", required=True)
    parser.add_argument("--coordinator", "--coordinator-endpoint",
                        dest="coordinator", required=True)
    parser.add_argument("--abort", "--abort-endpoint", dest="abort",
                        required=True)
    parser.add_argument("--model", default="",
                        help="Local Inkling-2-Mini model root (transformers/mlx) "
                             "or model name hint for the openai backend")
    parser.add_argument("--backend", choices=("auto", "transformers", "openai",
                                              "mlx"), default="auto")
    parser.add_argument("--upstream-url", default=None,
                        help="Loopback OpenAI-compatible base URL, e.g. "
                             "http://127.0.0.1:8000")
    parser.add_argument("--upstream-model", default="",
                        help="Served model name for the openai backend "
                             "(defaults to the --model directory name)")
    parser.add_argument("--upstream-timeout", type=float, default=120.0)
    parser.add_argument(
        "--allow-remote-image-urls", action="store_true",
        help="forward http(s) image URLs to the openai upstream instead of "
             "rejecting them (default: inline images/data URLs only)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--perf-log", default=None)
    parser.add_argument("--heartbeat-s", type=float,
                        default=READY_HEARTBEAT_S,
                        help="stage_ready heartbeat interval (tests use a "
                             "smaller value)")
    args = parser.parse_args(argv)

    backend = build_backend(args)
    stage = Inkling2Stage(
        name=args.name, recv_endpoint=args.recv,
        coordinator_endpoint=args.coordinator, abort_endpoint=args.abort,
        backend=backend, perf_log=args.perf_log,
        heartbeat_s=args.heartbeat_s)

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
