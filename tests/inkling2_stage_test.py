#!/usr/bin/env python3
"""CPU-only contract tests for the optional Inkling-2-Mini external VLM stage.

No test imports torch/transformers at module level, opens a GPU, or reads model
weights. Backends are deterministic stubs or stdlib loopback servers; the
transformers/mlx wiring is exercised with injected fakes. When pyzmq/msgpack
are installed, the transport tests drive real in-process ZeroMQ over both IPC
and loopback TCP.
"""

import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import queue
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
import unittest.mock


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
INK = load_module(
    "umminfer_inkling2_stage",
    REPO_ROOT / "python" / "umminfer_inkling2_stage.py")

try:
    import msgpack  # noqa: F401
    import zmq
    HAS_ZMQ = True
except ImportError:
    HAS_ZMQ = False

# The remote SM90 gate runs with UMMINFER_STRICT_SOCKET_TESTS=1 so a missing
# pyzmq/msgpack interpreter cannot silently turn the transport coverage into a
# skipped-but-green run.
if os.environ.get("UMMINFER_STRICT_SOCKET_TESTS") == "1" and not HAS_ZMQ:
    raise RuntimeError(
        "UMMINFER_STRICT_SOCKET_TESTS=1 requires pyzmq and msgpack")

TINY_PNG = FLUX.encode_png(16, 16, bytes(16 * 16 * 3))
OTHER_PNG = FLUX.encode_png(16, 16, bytes([1]) * 16 * 16 * 3)
TINY_DATA_URL = "data:image/png;base64," + __import__("base64").b64encode(
    TINY_PNG).decode("ascii")


def submit(request_id, inputs, params=None):
    message = {
        "type": "submit", "request_id": request_id,
        "data": {"request": {"inputs": inputs}},
    }
    if params is not None:
        message["data"]["request"]["params"] = params
    return message


def text_submit(request_id, text="hello", **params):
    return submit(request_id, {"messages": [{"role": "user", "content": text}]},
                  params or None)


class StubInklingBackend:
    """Deterministic scripted backend: records requests and yields events."""

    backend_name = "stub-inkling"
    model_id = "inkling2-stub"
    revision = "UNKNOWN"

    def __init__(self):
        self.calls = []
        self.loads = 0
        self.closes = 0
        self.started = threading.Event()
        self.aborted = threading.Event()

    def load(self):
        self.loads += 1

    def close(self):
        self.closes += 1

    @staticmethod
    def _texts(request):
        texts = []
        for message in request.messages:
            content = message["content"]
            if isinstance(content, str):
                texts.append(content)
            else:
                texts.extend(part["text"] for part in content
                             if part["type"] == "text")
        return texts

    def stream(self, request, abort_flag):
        self.calls.append(request)
        joined = "\n".join(self._texts(request))
        if "fail" in joined:
            raise RuntimeError("injected inkling backend failure")
        if "slow" in joined:
            self.started.set()
            try:
                for index in range(20):
                    if abort_flag is not None and abort_flag.is_set():
                        self.aborted.set()
                        raise INK.RequestAborted("aborted in stub stream")
                    time.sleep(0.02)
                    yield INK.InklingEvent(text=f"d{index}")
                yield INK.InklingEvent(
                    finish_reason="stop", generated_tokens=20, prompt_tokens=11)
            except GeneratorExit:
                # The stage closes the generator once its own abort check wins
                # at an event boundary; record cancellation on that path too.
                self.aborted.set()
                raise
            return
        chunks = ["你", "好", " Inkling", f" imgs={len(request.image_refs)}"]
        for chunk in chunks:
            if abort_flag is not None and abort_flag.is_set():
                self.aborted.set()
                raise INK.RequestAborted("aborted before stub output")
            yield INK.InklingEvent(text=chunk)
        yield INK.InklingEvent(
            finish_reason="stop", generated_tokens=4, prompt_tokens=12)


def make_stage(backend=None, heartbeat_s=1.0):
    return INK.Inkling2Stage(
        "inkling2", "ipc://unused-recv", "ipc://unused-done",
        "ipc://unused-abort", backend or StubInklingBackend(),
        heartbeat_s=heartbeat_s)


class ParseContractTests(unittest.TestCase):
    def test_text_messages_and_defaults(self):
        req = INK.parse_submit(text_submit("r", "  hi  "))
        self.assertEqual(req.max_tokens, 256)
        self.assertEqual(req.temperature, 0.0)
        self.assertFalse(req.stream)
        self.assertEqual(req.image_refs, ())
        self.assertEqual(req.messages[0]["role"], "user")
        self.assertEqual(req.messages[0]["content"],
                         [{"type": "text", "text": "  hi  "}])

    def test_params_are_validated(self):
        req = INK.parse_submit(text_submit(
            "r", "hi", max_new_tokens=64, temperature=0.7, stream=True))
        self.assertEqual((req.max_tokens, req.temperature, req.stream),
                         (64, 0.7, True))
        invalid_params = [
            {"max_new_tokens": "64"}, {"max_new_tokens": True},
            {"max_new_tokens": 0}, {"max_new_tokens": 2**31},
            {"temperature": -0.1}, {"temperature": 2.1},
            {"temperature": float("nan")}, {"temperature": "hot"},
            {"stream": "true"},
        ]
        for params in invalid_params:
            with self.subTest(params=params):
                with self.assertRaises(ValueError):
                    INK.parse_submit(text_submit("bad", "hi", **params))

    def test_top_level_image_binary_and_data_url(self):
        raw_req = INK.parse_submit(submit(
            "bin", {"messages": [{"role": "user", "content": "look"}],
                    "image": TINY_PNG}))
        self.assertEqual(raw_req.image_refs, ({"bytes": TINY_PNG},))
        last_content = raw_req.messages[-1]["content"]
        self.assertEqual(last_content[-1], {"type": "image",
                                            "ref": {"bytes": TINY_PNG}})

        url_req = INK.parse_submit(submit(
            "url", {"messages": [{"role": "user", "content": "look"}],
                    "image_url": TINY_DATA_URL}))
        self.assertEqual(url_req.image_refs, ({"bytes": TINY_PNG},))

        multi = INK.parse_submit(submit(
            "multi", {"messages": [{"role": "user", "content": "look"}],
                      "images": [TINY_PNG, OTHER_PNG]}))
        self.assertEqual([ref["bytes"] for ref in multi.image_refs],
                         [TINY_PNG, OTHER_PNG])

    def test_message_embedded_image_parts_and_ordering(self):
        req = INK.parse_submit(submit("mm", {
            "messages": [
                {"role": "system", "content": "you are helpful"},
                {"role": "user", "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url",
                     "image_url": {"url": TINY_DATA_URL}},
                    {"type": "image", "image": OTHER_PNG},
                ]}],
            "image": TINY_PNG}))
        refs = req.image_refs
        self.assertEqual([ref.get("bytes") for ref in refs],
                         [TINY_PNG, OTHER_PNG, TINY_PNG])
        user_parts = req.messages[1]["content"]
        self.assertEqual([part["type"] for part in user_parts],
                         ["text", "image", "image", "image"])
        # Top-level attachment is appended after embedded images.
        self.assertIs(user_parts[-1]["ref"]["bytes"], TINY_PNG)

    def test_top_level_image_without_user_turn_synthesizes_user_message(self):
        # Regression for list + tuple concatenation in attach_top_level_images.
        req = INK.parse_submit(submit("system-only", {
            "messages": [{"role": "system", "content": "be brief"}],
            "image": TINY_PNG}))
        self.assertEqual([m["role"] for m in req.messages],
                         ["system", "user"])
        user_content = req.messages[-1]["content"]
        self.assertEqual(user_content[-1],
                         {"type": "image", "ref": {"bytes": TINY_PNG}})
        self.assertEqual(req.image_refs, ({"bytes": TINY_PNG},))

    def test_http_image_url_is_kept_for_openai_rendering(self):
        req = INK.parse_submit(submit("remote", {
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "http://127.0.0.1:8000/x.png"}}]}]}))
        self.assertEqual(req.image_refs,
                         ({"url": "http://127.0.0.1:8000/x.png"},))
        rendered = INK.openai_messages(req.messages)
        self.assertEqual(
            rendered[0]["content"][0]["image_url"]["url"],
            "http://127.0.0.1:8000/x.png")

    def test_invalid_submits_fail_closed(self):
        invalid_inputs = [
            {},
            {"messages": []},
            {"messages": "nope"},
            {"messages": [{"role": "user"}]},
            {"messages": [{"role": "", "content": "x"}]},
            {"messages": [{"role": "user", "content": 42}]},
            {"messages": [{"role": "user", "content": [{"type": "weird"}]}]},
            {"messages": [{"role": "user", "content": [
                {"type": "text", "text": 7}]}]},
            {"messages": [{"role": "user", "content": [
                {"type": "image", "image": b"GIF89a-not-an-image"}]}]},
            {"messages": [{"role": "user", "content": [
                {"type": "image", "image": 42}]}]},
            {"messages": [{"role": "user", "content": "x"}],
             "image": b"not-an-image"},
            {"messages": [{"role": "user", "content": "x"}],
             "image_url": "file:///etc/passwd"},
            {"messages": [{"role": "user", "content": "x"}], "images": []},
            {"messages": [{"role": "user", "content": "x"}],
             "images": [TINY_PNG] * 17},
        ]
        for inputs in invalid_inputs:
            with self.subTest(inputs=repr(inputs)[:160]):
                with self.assertRaises(ValueError):
                    INK.parse_submit(submit("bad", inputs))
        bad_envelopes = [
            {"type": "submit", "request_id": "r"},
            {"type": "submit", "request_id": "r", "data": {}},
            {"type": "submit", "request_id": "r",
             "data": {"request": {}}},
            {"type": "submit", "request_id": "r",
             "data": {"request": {"inputs": {}}}},
        ]
        for message in bad_envelopes:
            with self.subTest(envelope=message):
                with self.assertRaises(ValueError):
                    INK.parse_submit(message)


class SSEAndLoopbackTests(unittest.TestCase):
    def test_parse_openai_data_shapes(self):
        event = INK.parse_openai_data(json.dumps(
            {"choices": [{"delta": {"content": "你"},
                          "finish_reason": None}]}))
        self.assertEqual(event.text, "你")
        self.assertIsNone(event.finish_reason)

        meta = INK.parse_openai_data(json.dumps({
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}))
        self.assertEqual(meta.finish_reason, "stop")
        self.assertEqual((meta.prompt_tokens, meta.generated_tokens), (10, 5))

        usage_only = INK.parse_openai_data(json.dumps(
            {"choices": [], "usage": {"prompt_tokens": 3,
                                       "completion_tokens": 9}}))
        self.assertEqual((usage_only.prompt_tokens,
                          usage_only.generated_tokens), (3, 9))
        self.assertIsNone(INK.parse_openai_data("[DONE]"))
        self.assertIsNone(INK.parse_openai_data(""))
        with self.assertRaises(ValueError):
            INK.parse_openai_data("{not json")

    def test_loopback_upstream_allowlist(self):
        for url in ("http://127.0.0.1:8000", "http://localhost:8000/v1",
                    "http://[::1]:8000"):
            self.assertEqual(INK.validate_loopback_upstream(url),
                             url.rstrip("/"))
        for url in ("http://0.0.0.0:8000", "http://192.168.1.10:8000",
                    "http://example.com:8000", "http://127.0.0.1",
                    "ftp://127.0.0.1:8000", "", "  "):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    INK.validate_loopback_upstream(url)

    def test_openai_backend_streams_from_real_loopback_sse(self):
        scripted = [
            json.dumps({"choices": [{"delta": {"content": "Hel"},
                                     "finish_reason": None}]}),
            json.dumps({"choices": [{"delta": {"content": "lo"},
                                     "finish_reason": None}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 7,
                                  "completion_tokens": 2}}),
        ]
        captured = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured["body"] = json.loads(self.rfile.read(length))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for payload in scripted:
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.01)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            backend = INK.OpenAICompatibleBackend(
                f"http://127.0.0.1:{server.server_address[1]}",
                model="Inkling-2-Mini")
            req = INK.InklingRequest(
                messages=({"role": "user", "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image", "ref": {"bytes": TINY_PNG}}]},),
                image_refs=({"bytes": TINY_PNG},), max_tokens=8,
                temperature=0.0, stream=True)
            events = list(backend.stream(req, threading.Event()))
            self.assertEqual("".join(e.text for e in events), "Hello")
            terminal = events[-1]
            self.assertEqual(terminal.finish_reason, "stop")
            self.assertEqual((terminal.prompt_tokens,
                               terminal.generated_tokens), (7, 2))
            body = captured["body"]
            self.assertTrue(body["stream"])
            self.assertEqual(body["max_tokens"], 8)
            self.assertEqual(body["stream_options"], {"include_usage": True})
            image_part = body["messages"][0]["content"][1]
            self.assertEqual(image_part["type"], "image_url")
            self.assertTrue(
                image_part["image_url"]["url"].startswith(
                    "data:image/png;base64,"))
            self.assertIn("Inkling-2-Mini", body["model"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_openai_backend_reports_unreachable_upstream(self):
        # Keep the probe socket bound (but not listening) for the whole test so
        # the ephemeral port cannot be reused by another process. A connect to
        # a bound non-listening port is refused immediately.
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.addCleanup(sock.close)
        port = sock.getsockname()[1]
        backend = INK.OpenAICompatibleBackend(f"http://127.0.0.1:{port}")
        ink_req = INK.parse_submit(text_submit("r", "hi"))
        with self.assertRaisesRegex(RuntimeError, "unreachable"):
            list(backend.stream(ink_req, threading.Event()))


class FakeSSEResponse:
    """Minimal iterable/readline SSE response for the urlopen injection seam."""

    def __init__(self, lines):
        self._lines = [line if isinstance(line, bytes)
                       else line.encode("utf-8") for line in lines]
        self._index = 0

    def readline(self):
        if self._index < len(self._lines):
            line = self._lines[self._index]
            self._index += 1
            return line
        return b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def sse_lines(chunks, usage=None, finish="stop"):
    lines = []
    for text in chunks:
        lines.append(f'data: {json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": None}]})}')
    terminal = {"choices": [{"delta": {}, "finish_reason": finish}]}
    if usage is not None:
        terminal["usage"] = usage
    lines.append(f"data: {json.dumps(terminal)}")
    lines.append("data: [DONE]")
    return lines


class OpenAIProcessContractTests(unittest.TestCase):
    def _stage_with_fake_upstream(self, lines, **backend_kwargs):
        captured = []

        def fake_urlopen(request, timeout=None):
            captured.append(request)
            return FakeSSEResponse(lines)

        backend = INK.OpenAICompatibleBackend(
            "http://127.0.0.1:8000", urlopen=fake_urlopen, **backend_kwargs)
        stage = make_stage(backend)
        emitted = []
        stage.emit = emitted.append
        return stage, emitted, captured

    def test_openai_events_flow_through_stage_process_with_usage(self):
        lines = sse_lines(["Hel", "lo"],
                           usage={"prompt_tokens": 7, "completion_tokens": 2})
        stage, emitted, captured = self._stage_with_fake_upstream(lines)
        stage.process(text_submit("r", "hi", stream=True))
        streams = [m for m in emitted if m["type"] == "stream"]
        complete = [m for m in emitted if m["type"] == "complete"][-1]
        self.assertEqual([m["chunk"]["text"] for m in streams], ["Hel", "lo"])
        self.assertTrue(complete["success"])
        result = complete["result"]
        self.assertEqual(result["text"], "Hello")
        self.assertEqual(result["generated_token_count"], 2)
        self.assertEqual(result["prompt_tokens"], 7)
        self.assertEqual(result["finish_reason"], "stop")
        # The request reached the loopback endpoint with streaming + usage.
        request = captured[0]
        self.assertTrue(request.full_url.endswith("/chat/completions"))
        body = json.loads(request.data.decode("utf-8"))
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})

    def test_openai_without_usage_still_completes_successfully(self):
        # Servers that ignore stream_options.include_usage omit counts; the
        # C++ contract treats counts as optional, so this is success.
        lines = sse_lines(["ok"], usage=None)
        stage, emitted, _ = self._stage_with_fake_upstream(lines)
        stage.process(text_submit("r", "hi"))
        complete = [m for m in emitted if m["type"] == "complete"][-1]
        self.assertTrue(complete["success"], complete.get("error"))
        self.assertEqual(complete["result"]["text"], "ok")
        self.assertNotIn("generated_token_count", complete["result"])
        self.assertNotIn("generated_tokens", complete["result"])
        self.assertEqual(complete["result"]["finish_reason"], "stop")

    def test_remote_image_url_rejected_by_default_and_forwarded_when_allowed(self):
        remote_message = submit("remote-img", {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url",
                 "image_url": {"url": "http://127.0.0.1:9/shot.png"}}]}]})
        lines = sse_lines(["seen"], usage={"prompt_tokens": 1,
                                           "completion_tokens": 1})

        stage, emitted, captured = self._stage_with_fake_upstream(lines)
        stage.process(remote_message)
        complete = [m for m in emitted if m["type"] == "complete"][-1]
        self.assertFalse(complete["success"])
        self.assertIn("remote http(s) image URLs are disabled",
                      complete["error"])
        self.assertEqual(captured, [])

        allowed_stage, allowed_emitted, allowed_captured = \
            self._stage_with_fake_upstream(
                lines, allow_remote_image_urls=True)
        allowed_stage.process(remote_message)
        ok_complete = [m for m in allowed_emitted
                       if m["type"] == "complete"][-1]
        self.assertTrue(ok_complete["success"], ok_complete.get("error"))
        body = json.loads(allowed_captured[0].data.decode("utf-8"))
        image_part = body["messages"][0]["content"][1]
        self.assertEqual(
            image_part["image_url"]["url"], "http://127.0.0.1:9/shot.png")


class StageProcessContractTests(unittest.TestCase):
    def test_streaming_process_emits_deltas_and_complete(self):
        stage = make_stage()
        emitted = []
        stage.emit = emitted.append
        message = text_submit("r", "hi", max_new_tokens=16, stream=True)
        stage.process(message)
        streams = [m for m in emitted if m["type"] == "stream"]
        completes = [m for m in emitted if m["type"] == "complete"]
        self.assertEqual([m["request_id"] for m in streams], ["r"] * 4)
        self.assertEqual([m["from_stage"] for m in streams],
                         ["inkling2"] * 4)
        self.assertEqual(
            set(streams[0]), {"type", "request_id", "from_stage", "chunk"})
        self.assertEqual(
            [m["chunk"]["text"] for m in streams],
            ["你", "好", " Inkling", " imgs=0"])
        self.assertEqual(len(completes), 1)
        complete = completes[0]
        self.assertTrue(complete["success"])
        self.assertEqual(complete["from_stage"], "inkling2")
        result = complete["result"]
        self.assertEqual(result["text"], "你好 Inkling imgs=0")
        self.assertEqual(result["generated_token_count"], 4)
        self.assertEqual(result["generated_tokens"], 4)
        self.assertEqual(result["prompt_tokens"], 12)
        self.assertEqual(result["finish_reason"], "stop")

    def test_non_streaming_process_emits_only_complete(self):
        stage = make_stage()
        emitted = []
        stage.emit = emitted.append
        stage.process(text_submit("r", "hi", stream=False))
        self.assertFalse([m for m in emitted if m["type"] == "stream"])
        self.assertEqual(len([m for m in emitted if m["type"] == "complete"]), 1)

    def test_invalid_request_emits_one_failure_without_backend(self):
        backend = StubInklingBackend()
        stage = make_stage(backend)
        emitted = []
        stage.emit = emitted.append
        stage.process(submit("bad", {"messages": []}))
        self.assertEqual(backend.calls, [])
        self.assertEqual(len(emitted), 1)
        self.assertFalse(emitted[0]["success"])
        self.assertIn("messages", emitted[0]["error"])

    def test_backend_error_then_recovery_in_same_stage(self):
        stage = make_stage()
        emitted = []
        stage.emit = emitted.append
        stage.process(text_submit("fail", "please fail"))
        failed = [m for m in emitted if m["type"] == "complete"][-1]
        self.assertFalse(failed["success"])
        self.assertIn("injected", failed["error"])
        stage.process(text_submit("ok", "recover"))
        ok = [m for m in emitted if m["type"] == "complete"][-1]
        self.assertTrue(ok["success"])
        self.assertEqual(ok["result"]["text"], "你好 Inkling imgs=0")

    def test_abort_tombstone_before_process_emits_nothing(self):
        backend = StubInklingBackend()
        stage = make_stage(backend)
        emitted = []
        stage.emit = emitted.append
        stage.aborted["before"] = time.monotonic() + 60
        stage.process(text_submit("before", "never"))
        self.assertEqual(emitted, [])
        self.assertEqual(backend.calls, [])

    def test_abort_during_generation_raises_and_emits_no_complete(self):
        backend = StubInklingBackend()
        stage = make_stage(backend)
        emitted = []
        stage.emit = emitted.append
        flag = threading.Event()
        stage.local.pool_thread = True
        stage.local.abort_flag = flag

        def cancel_soon():
            time.sleep(0.05)
            flag.set()

        threading.Thread(target=cancel_soon, daemon=True).start()
        stage.process(text_submit("during", "slow"))
        self.assertTrue(backend.aborted.wait(timeout=2))
        self.assertFalse([m for m in emitted if m["type"] == "complete"])
        # The worker-local flag is the same object the backend observed.
        self.assertTrue(flag.is_set())

    def test_outbox_suppresses_stream_and_complete_after_abort(self):
        stage = make_stage()
        emitted = []
        stage.emit = emitted.append
        stage.outbox.put({"type": "stream", "request_id": "cancelled",
                          "from_stage": "inkling2",
                          "chunk": {"text": "late delta"}})
        stage.outbox.put(stage.complete_message(
            "cancelled", True, text="late", generated_tokens=1,
            finish_reason="stop"))
        stage.aborted["cancelled"] = time.monotonic() + 60
        stage.drain_outbox()
        self.assertEqual(emitted, [])

        stage.outbox.put({"type": "stream", "request_id": "shutdown",
                          "from_stage": "inkling2",
                          "chunk": {"text": "late delta"}})
        stage.running = False
        stage.drain_outbox()
        self.assertEqual(emitted, [])

    def test_finished_marker_clears_inflight_and_tombstone(self):
        stage = make_stage()
        stage.inflight.add("r")
        stage.abort_flags["r"] = threading.Event()
        stage.aborted["r"] = time.monotonic() + 60
        stage.outbox.put(INK._Finished("r"))
        stage.drain_outbox()
        self.assertEqual(stage.inflight, set())
        self.assertNotIn("r", stage.abort_flags)
        self.assertNotIn("r", stage.aborted)


class BackendWiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="umm-inkling-test-")
        self.model_root = Path(self.tmp.name) / "Inkling-2-Mini"
        self.model_root.mkdir()
        (self.model_root / "config.json").write_text(json.dumps({
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"]}),
            encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_offline_config_fail_closed(self):
        missing = Path(self.tmp.name) / "absent"
        with self.assertRaisesRegex(ValueError, "existing local"):
            INK.read_inkling_config(missing)
        no_config = Path(self.tmp.name) / "no-config"
        no_config.mkdir()
        with self.assertRaisesRegex(ValueError, "missing config.json"):
            INK.read_inkling_config(no_config)
        wrong = Path(self.tmp.name) / "wrong"
        wrong.mkdir()
        (wrong / "config.json").write_text(
            json.dumps({"model_type": "qwen38"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inkling2_loop"):
            INK.read_inkling_config(wrong)
        config = INK.read_inkling_config(self.model_root)
        self.assertEqual(config["model_type"], "inkling2_loop")

    def test_factory_selection(self):
        args = types.SimpleNamespace(
            backend="openai", upstream_url="http://127.0.0.1:8000",
            upstream_model="", model=str(self.model_root),
            upstream_timeout=10.0, gpu=0)
        backend = INK.build_backend(args)
        self.assertIsInstance(backend, INK.OpenAICompatibleBackend)
        self.assertEqual(backend.model_id, "Inkling-2-Mini")

        args.backend = "transformers"
        backend = INK.build_backend(args)
        self.assertIsInstance(backend, INK.TransformersInklingBackend)
        self.assertEqual(backend.gpu, 0)

        args.backend = "mlx"
        backend = INK.build_backend(args)
        self.assertIsInstance(backend, INK.MLXInklingBackend)

        args.backend = "auto"
        args.upstream_url = None
        with unittest.mock.patch.object(INK.sys, "platform", "linux"):
            backend = INK.build_backend(args)
        self.assertIsInstance(backend, INK.TransformersInklingBackend)

        args.backend = "openai"
        args.upstream_url = None
        with self.assertRaises(SystemExit):
            INK.build_backend(args)

    def test_transformers_backend_stub_stream_mapping(self):
        class StubCuda:
            def __init__(self):
                self.selected = []

            def is_available(self):
                return True

            def device_count(self):
                return 8

            def set_device(self, gpu):
                self.selected.append(gpu)

            def empty_cache(self):
                pass

        class StubTorch:
            bfloat16 = "bf16"
            cuda = StubCuda()

        class StubIds:
            shape = (1, 10)

            def to(self, device):
                return self

        class StubTokenizer:
            eos_token_id = 200006

        class StubProcessor:
            tokenizer = StubTokenizer()
            last_images = None

            def apply_chat_template(self, messages, tokenize=False,
                                    add_generation_prompt=True):
                return "PROMPT"

            def __call__(self, text=None, images=None, return_tensors=None):
                StubProcessor.last_images = images
                return {"input_ids": StubIds()}

        class StubSeq:
            # Mirrors one row of transformers output.sequences: 1D token ids.
            shape = (14,)

            def __getitem__(self, index):
                return self

            def item(self):
                return 200006

        class StubOutput:
            sequences = [StubSeq()]

        class StubModel:
            def eval(self):
                return self

            def generate(self, **kwargs):
                streamer = kwargs["streamer"]
                streamer.put("你")
                streamer.put("好")
                streamer.end()
                return StubOutput()

        class FakeStreamer:
            def __init__(self, tokenizer, **kwargs):
                self.queue = queue.Queue()

            def put(self, text):
                self.queue.put(text)

            def end(self):
                self.queue.put(None)

            def __iter__(self):
                return self

            def __next__(self):
                item = self.queue.get()
                if item is None:
                    raise StopIteration
                return item

        pretrained_calls = []

        def record_processor(path, **kwargs):
            pretrained_calls.append(("processor", kwargs))
            return StubProcessor()

        def record_model(path, **kwargs):
            pretrained_calls.append(("model", kwargs))
            return StubModel()

        stub_tf = types.SimpleNamespace(
            AutoProcessor=types.SimpleNamespace(
                from_pretrained=record_processor),
            AutoModelForImageTextToText=types.SimpleNamespace(
                from_pretrained=record_model))
        backend = INK.TransformersInklingBackend(
            self.model_root, gpu=2, torch_module=StubTorch(),
            transformers_module=stub_tf, streamer_cls=FakeStreamer,
            image_opener=lambda stream: types.SimpleNamespace(
                convert=lambda mode: types.SimpleNamespace()))
        backend.load()
        self.assertEqual(StubTorch.cuda.selected, [2])
        self.assertTrue(pretrained_calls, "from_pretrained must be called")
        self.assertTrue(
            all(kwargs.get("local_files_only") is True
                for _, kwargs in pretrained_calls),
            "transformers load must be strictly offline: "
            f"{pretrained_calls}")
        self.assertTrue(
            os.environ.get("HF_HUB_OFFLINE") == "1"
            and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
            "offline env vars must be set before the load")
        req = INK.InklingRequest(
            messages=({"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image", "ref": {"bytes": TINY_PNG}}]},),
            image_refs=({"bytes": TINY_PNG},), max_tokens=8,
            temperature=0.0, stream=True)
        events = list(backend.stream(req, threading.Event()))
        self.assertEqual("".join(e.text for e in events if e.text), "你好")
        terminal = events[-1]
        self.assertEqual(terminal.finish_reason, "stop")
        self.assertEqual(terminal.generated_tokens, 4)
        self.assertEqual(terminal.prompt_tokens, 10)
        self.assertEqual(len(StubProcessor.last_images), 1)
        backend.close()

    def test_transformers_backend_abort_stops_stream(self):
        class FakeStreamer:
            def __init__(self, tokenizer, **kwargs):
                self.queue = queue.Queue()
                self.queue.put("chunk")
                self.queue.put(None)

            def __iter__(self):
                return self

            def __next__(self):
                item = self.queue.get()
                if item is None:
                    raise StopIteration
                return item

        class StubTorch:
            bfloat16 = "bf16"

            class cuda:
                @staticmethod
                def is_available():
                    return True

                @staticmethod
                def device_count():
                    return 1

                @staticmethod
                def set_device(gpu):
                    pass

                @staticmethod
                def empty_cache():
                    pass

        class StubProcessor:
            tokenizer = types.SimpleNamespace(eos_token_id=200006)

            def apply_chat_template(self, *args, **kwargs):
                return "PROMPT"

            def __call__(self, **kwargs):
                return {"input_ids": types.SimpleNamespace(shape=(1, 3),
                                                           to=lambda d: None)}

        class StubModel:
            def eval(self):
                return self

            def generate(self, **kwargs):
                return types.SimpleNamespace(sequences=[])

        pretrained_calls = []

        def record_processor(path, **kwargs):
            pretrained_calls.append(("processor", kwargs))
            return StubProcessor()

        def record_model(path, **kwargs):
            pretrained_calls.append(("model", kwargs))
            return StubModel()

        stub_tf = types.SimpleNamespace(
            AutoProcessor=types.SimpleNamespace(
                from_pretrained=record_processor),
            AutoModelForImageTextToText=types.SimpleNamespace(
                from_pretrained=record_model))
        backend = INK.TransformersInklingBackend(
            self.model_root, torch_module=StubTorch(),
            transformers_module=stub_tf, streamer_cls=FakeStreamer)
        backend.load()
        self.assertTrue(
            all(kwargs.get("local_files_only") is True
                for _, kwargs in pretrained_calls))
        flag = threading.Event()
        flag.set()
        req = INK.InklingRequest(messages=(), image_refs=(), max_tokens=4,
                                 temperature=0.0, stream=True)
        with self.assertRaises(INK.RequestAborted):
            list(backend.stream(req, flag))

    def test_mlx_backend_stub_stream_mapping(self):
        class FakeProcessor:
            config = {}

            def apply_chat_template(self, messages, tokenize=False,
                                    add_generation_prompt=True):
                return "MLX-PROMPT"

        class FakeMLXVlm:
            @staticmethod
            def load(path):
                return ("mlx-model", FakeProcessor())

            @staticmethod
            def stream_generate(model, processor, prompt, image=None,
                                max_tokens=0, temp=0.0):
                yield types.SimpleNamespace(
                    text="MLX", finish_reason=None, generation_tokens=1,
                    prompt_tokens=9)
                yield types.SimpleNamespace(
                    text="ok", finish_reason="stop", generation_tokens=2,
                    prompt_tokens=9)

        backend = INK.MLXInklingBackend(str(self.model_root),
                                       vlm_module=FakeMLXVlm)
        backend.load()
        req = INK.InklingRequest(
            messages=({"role": "user", "content": "hi"},), image_refs=(),
            max_tokens=8, temperature=0.0, stream=True)
        events = list(backend.stream(req, threading.Event()))
        self.assertEqual("".join(e.text for e in events), "MLXok")
        self.assertEqual(events[-1].finish_reason, "stop")
        self.assertEqual(events[-1].generated_tokens, 2)
        self.assertEqual(events[-1].prompt_tokens, 9)


@unittest.skipUnless(HAS_ZMQ, "pyzmq and msgpack required for socket tests")
class SocketContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="umm-inkling-socket-")
        self.resources = []

    def tearDown(self):
        for cleanup in reversed(self.resources):
            cleanup()
        self.tmp.cleanup()

    def free_tcp_endpoint(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return f"tcp://127.0.0.1:{sock.getsockname()[1]}"

    def start_pair(self, transport, backend=None, heartbeat_s=1.0):
        if transport == "ipc":
            base = Path(self.tmp.name)
            recv_ep = f"ipc://{base}/inkling-recv"
            done_ep = f"ipc://{base}/inkling-done"
            abort_ep = f"ipc://{base}/inkling-abort"
        else:
            recv_ep, done_ep, abort_ep = (
                self.free_tcp_endpoint() for _ in range(3))
        ctx = zmq.Context()
        done = ctx.socket(zmq.PULL)
        done.RCVTIMEO = 3000
        done.LINGER = 0
        done.bind(done_ep)
        abort_pub = ctx.socket(zmq.PUB)
        abort_pub.LINGER = 0
        abort_pub.bind(abort_ep)
        stage = INK.Inkling2Stage(
            "inkling2", recv_ep, done_ep, abort_ep,
            backend or StubInklingBackend(), heartbeat_s=heartbeat_s)
        stage.start()
        thread = threading.Thread(target=stage.run, daemon=True)
        thread.start()
        ready = INK.unpack_message(done.recv())
        self.assertEqual(ready, {"type": "stage_ready",
                                  "from_stage": "inkling2"})
        push = ctx.socket(zmq.PUSH)
        push.LINGER = 0
        push.connect(recv_ep)
        time.sleep(0.05)  # allow the abort SUB subscription to propagate

        def cleanup():
            if thread.is_alive():
                push.send(INK.pack_message({"type": "shutdown"}), zmq.NOBLOCK)
                thread.join(timeout=5)
            if thread.is_alive():
                stage.running = False
                thread.join(timeout=5)
            self.assertFalse(thread.is_alive(), "stage did not shut down")
            for sock in (push, abort_pub, done):
                sock.close(linger=0)
            ctx.term()
            stage.close()

        self.resources.append(cleanup)
        return stage, push, abort_pub, done, thread

    def recv_until(self, sock, message_type, request_id=None, timeout=4.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                message = INK.unpack_message(sock.recv())
            except zmq.Again:
                continue
            if message.get("type") == message_type and (
                    request_id is None
                    or message.get("request_id") == request_id):
                return message
        raise AssertionError(
            f"no {message_type} for {request_id} within {timeout}s")

    def drain_for(self, sock, seconds):
        sock.RCVTIMEO = 200
        frames = []
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                frames.append(INK.unpack_message(sock.recv()))
            except zmq.Again:
                pass
        sock.RCVTIMEO = 3000
        return frames

    def test_ipc_text_stream_complete_and_heartbeat(self):
        stage, push, abort_pub, done, thread = self.start_pair(
            "ipc", heartbeat_s=0.05)
        push.send(INK.pack_message(text_submit(
            "r", "hello", max_new_tokens=16, stream=True)))
        first_stream = self.recv_until(done, "stream", "r")
        self.assertEqual(first_stream["chunk"]["text"], "你")
        self.assertEqual(first_stream["from_stage"], "inkling2")
        self.assertEqual(
            set(first_stream),
            {"type", "request_id", "from_stage", "chunk"})
        complete = self.recv_until(done, "complete", "r")
        self.assertTrue(complete["success"])
        result = complete["result"]
        self.assertEqual(result["text"], "你好 Inkling imgs=0")
        self.assertEqual(result["generated_token_count"], 4)
        self.assertEqual(result["finish_reason"], "stop")
        # Deadline-driven heartbeat count (the idle loop ticks ~100 ms even
        # with a small heartbeat interval).
        deadline = time.monotonic() + 2.0
        ready_count = 0
        done.RCVTIMEO = 200
        while time.monotonic() < deadline and ready_count < 3:
            try:
                message = INK.unpack_message(done.recv())
                if message.get("type") == "stage_ready":
                    ready_count += 1
            except zmq.Again:
                pass
        done.RCVTIMEO = 3000
        self.assertGreaterEqual(ready_count, 3)
        push.send(INK.pack_message({"type": "shutdown"}))
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())

    def test_ipc_multimodal_submit_reaches_backend_in_order(self):
        backend = StubInklingBackend()
        stage, push, abort_pub, done, thread = self.start_pair("ipc", backend)
        message = submit("mm", {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url",
                 "image_url": {"url": TINY_DATA_URL}}]}],
            "image": OTHER_PNG}, params={"stream": True})
        push.send(INK.pack_message(message))
        complete = self.recv_until(done, "complete", "mm")
        self.assertTrue(complete["success"], complete.get("error"))
        req = backend.calls[-1]
        self.assertEqual([ref.get("bytes") for ref in req.image_refs],
                         [TINY_PNG, OTHER_PNG])
        self.assertIn("imgs=2", complete["result"]["text"])
        push.send(INK.pack_message({"type": "shutdown"}))
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())

    def test_tcp_abort_before_during_after_and_recovery(self):
        backend = StubInklingBackend()
        stage, push, abort_pub, done, thread = self.start_pair(
            "tcp", backend)

        # Abort on the reliable PULL channel before the submit: tombstone.
        push.send(INK.pack_message({"type": "abort", "request_id": "before"}))
        push.send(INK.pack_message(text_submit("before", "never")))
        # Wait until the control thread has consumed the tombstone+submit
        # pair instead of relying on a fixed sleep.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (
                stage.pending or "before" in stage.aborted):
            time.sleep(0.01)
        self.assertEqual([c.request_id for c in backend.calls], [])
        frames = self.drain_for(done, 0.4)
        self.assertFalse(any(m.get("type") == "complete"
                             and m.get("request_id") == "before"
                             for m in frames))

        # Abort on the SUB/PUB control channel mid-stream.
        push.send(INK.pack_message(text_submit("during", "slow", stream=True)))
        self.recv_until(done, "stream", "during", timeout=3)
        abort_pub.send(INK.pack_message(
            {"type": "abort", "request_id": "during"}))
        self.assertTrue(backend.aborted.wait(timeout=2))
        deadline = time.monotonic() + 2
        while stage.inflight and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(stage.inflight, set())
        frames = self.drain_for(done, 0.8)
        self.assertFalse(any(m.get("type") == "complete"
                             and m.get("request_id") == "during"
                             for m in frames),
                         "aborted request must not emit a complete")

        # A completed request followed by a late abort stays terminal.
        push.send(INK.pack_message(text_submit("after", "fast")))
        completed = self.recv_until(done, "complete", "after")
        self.assertTrue(completed["success"])
        abort_pub.send(INK.pack_message(
            {"type": "abort", "request_id": "after"}))
        frames = self.drain_for(done, 0.5)
        self.assertFalse(any(m.get("type") == "complete"
                             and m.get("request_id") == "after"
                             for m in frames))

        # The control plane recovers and the next request succeeds.
        push.send(INK.pack_message(text_submit("retry", "recover")))
        retry = self.recv_until(done, "complete", "retry")
        self.assertTrue(retry["success"], retry.get("error"))
        self.assertEqual(retry["result"]["text"], "你好 Inkling imgs=0")

        push.send(INK.pack_message({"type": "shutdown"}))
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertGreaterEqual(backend.closes, 1)

    def test_ipc_error_recovery_and_shutdown_with_active_work(self):
        backend = StubInklingBackend()
        stage, push, abort_pub, done, thread = self.start_pair("ipc", backend)
        push.send(INK.pack_message(text_submit("fail", "fail")))
        failed = self.recv_until(done, "complete", "fail")
        self.assertFalse(failed["success"])
        push.send(INK.pack_message(text_submit("ok", "ok")))
        recovered = self.recv_until(done, "complete", "ok")
        self.assertTrue(recovered["success"])

        push.send(INK.pack_message(text_submit("shutdown-job", "slow")))
        self.assertTrue(backend.started.wait(timeout=2))
        push.send(INK.pack_message({"type": "shutdown"}))
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(backend.aborted.wait(timeout=1))


class ServiceDiscoveryTests(unittest.TestCase):
    def test_inkling2_is_registered_optional_vlm_launcher(self):
        service = load_module(
            "umminfer_service_inkling2_test",
            REPO_ROOT / "python" / "umminfer_service.py")
        self.assertIn("inkling2", service.STAGE_KINDS)
        stage = {"name": "inkling2", "kind": "inkling2",
                 "model": "/data01/models/Inkling-2-Mini", "gpu": 3,
                 "launcher": "python/umminfer_inkling2_stage.py",
                 "args": ["--backend", "transformers"]}
        service.validate_stage(stage, "test")
        config = {
            "run_dir": "run", "log_dir": "logs", "ipc_dir": "ipc",
            "binary": "umm-infer", "stage_binary_dir": "bin",
            "model": "qwen", "host": "127.0.0.1", "port": 43998,
            "vlm_stage": "inkling2",
            "native_stages": [
                {"name": "qwen38", "kind": "qwen38",
                 "model": "models/qwen", "gpu": 3},
                stage,
            ],
        }
        supervisor = service.Supervisor(config)
        argv = supervisor.by_name["server"].argv
        self.assertEqual(argv[argv.index("--vlm-entry") + 1], "inkling2")
        self.assertEqual(
            argv[argv.index("--vlm-entry-endpoint") + 1],
            "ipc://ipc/inkling2")
        child = supervisor.by_name["inkling2"].argv
        self.assertEqual(child[1], "python/umminfer_inkling2_stage.py")
        self.assertIn("--coordinator", child)
        self.assertEqual(child[child.index("--backend") + 1], "transformers")
        shipped = json.loads(
            (REPO_ROOT / "service" / "native-service.json").read_text(
                encoding="utf-8"))
        self.assertEqual(shipped["vlm_stage"], "qwen38")
        self.assertFalse(any(
            item.get("kind") == "inkling2"
            for item in shipped["native_stages"]
            + shipped.get("optional_stages", [])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
