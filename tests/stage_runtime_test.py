#!/usr/bin/env python3
"""Contract tests for the shared external-stage runtime microkernel.

Pure-logic coverage (AbortRegistry tombstones/flags, outbox suppression, wire
builders) runs without ZeroMQ. The socket loop, heartbeat, clean shutdown and
control_reload two-phase-commit coverage needs pyzmq + msgpack and is skipped
unless they import; UMMINFER_STRICT_SOCKET_TESTS=1 turns a missing dependency
into a hard failure instead of a skipped-but-green run.

Usage:
    python3 -I tests/stage_runtime_test.py
    UMMINFER_STRICT_SOCKET_TESTS=1 python3 -I tests/stage_runtime_test.py
"""

import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import umminfer_stage_runtime as rt  # noqa: E402

try:
    import msgpack  # noqa: F401
    import zmq
    HAS_ZMQ = True
except ImportError:
    HAS_ZMQ = False

if os.environ.get("UMMINFER_STRICT_SOCKET_TESTS") == "1" and not HAS_ZMQ:
    raise RuntimeError(
        "UMMINFER_STRICT_SOCKET_TESTS=1 requires pyzmq and msgpack")


def free_tcp_endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{sock.getsockname()[1]}"


# ---------------------------------------------------------------------------
# AbortRegistry: tombstones, live flags, suppression and TTL eviction
# ---------------------------------------------------------------------------


class AbortRegistryTests(unittest.TestCase):
    def test_tombstone_before_submit_is_consumed_once(self):
        reg = rt.AbortRegistry(ttl_s=60.0)
        reg.record("early")
        self.assertTrue(reg.is_suppressed("early"))
        # The control thread pops the tombstone when dispatching the submit.
        self.assertTrue(reg.consume("early"))
        self.assertFalse(reg.is_suppressed("early"))
        # A second consume must not report a stale abort.
        self.assertFalse(reg.consume("early"))

    def test_record_sets_live_inflight_flag(self):
        reg = rt.AbortRegistry()
        flag = reg.new_flag("live")
        self.assertFalse(flag.is_set())
        reg.record("live")
        self.assertTrue(flag.is_set())
        self.assertTrue(reg.is_suppressed("live"))
        # A pool thread reads its own flag rather than the tombstone map.
        reg.local.pool_thread = True
        reg.local.abort_flag = flag
        self.assertTrue(reg.consume("live"))
        reg.local.pool_thread = False
        reg.local.abort_flag = None

    def test_record_removes_queued_submit(self):
        reg = rt.AbortRegistry()
        reg.pending.append({"request_id": "a"})
        reg.pending.append({"request_id": "b"})
        removed = reg.record("a")
        self.assertTrue(removed)
        self.assertEqual([m["request_id"] for m in reg.pending], ["b"])

    def test_finish_clears_flag_and_tombstone(self):
        reg = rt.AbortRegistry()
        reg.new_flag("r")
        reg.record("r")
        reg.finish("r")
        self.assertNotIn("r", reg.flags)
        self.assertNotIn("r", reg.tombstones)

    def test_tombstone_expires_after_ttl(self):
        reg = rt.AbortRegistry(ttl_s=0.02)
        reg.record("late")
        self.assertTrue(reg.is_suppressed("late"))
        deadline = time.monotonic() + 1.0
        while "late" in reg.tombstones and time.monotonic() < deadline:
            time.sleep(0.01)
            reg.expire()
        self.assertNotIn("late", reg.tombstones)


# ---------------------------------------------------------------------------
# Outbox late-output suppression
# ---------------------------------------------------------------------------


class OutboxSuppressionTests(unittest.TestCase):
    def _stage(self):
        stage = rt.ExternalStageServer(
            "t", "ipc:///tmp/r", "ipc:///tmp/c", "ipc:///tmp/a")

        def process(message, abort_flag):
            stage.emit({"type": "complete", "request_id": message["request_id"],
                        "from_stage": "t", "success": True,
                        "result": {}, "error": None})

        stage.process = process
        return stage

    def test_suppression_drops_frames_for_aborted_or_stopped(self):
        stage = self._stage()
        emitted = []
        stage.emit = emitted.append
        stage._should_suppress_outbox = lambda item: (
            not stage.running or item.get("request_id") in stage.aborted)

        stage.outbox.put({"type": "stream", "request_id": "cancelled"})
        stage.aborted["cancelled"] = time.monotonic() + 60
        stage.outbox.put({"type": "stream", "request_id": "stopped"})
        stage.running = False
        stage.drain_outbox()
        self.assertEqual(emitted, [])

    def test_finished_marker_reaps_inflight_without_emitting(self):
        stage = self._stage()
        emitted = []
        stage.emit = emitted.append
        stage.inflight.add("r")
        stage.abort_flags["r"] = threading.Event()
        stage.aborted["r"] = time.monotonic() + 60
        stage.outbox.put(rt._Finished("r"))
        stage.drain_outbox()
        self.assertEqual(stage.inflight, set())
        self.assertNotIn("r", stage.abort_flags)
        self.assertNotIn("r", stage.aborted)
        self.assertEqual(emitted, [])

    def test_unsuppressed_frame_is_forwarded(self):
        stage = self._stage()
        emitted = []
        stage.emit = emitted.append
        stage.outbox.put({"type": "complete", "request_id": "ok"})
        stage.drain_outbox()
        self.assertEqual([m["request_id"] for m in emitted], ["ok"])


# ---------------------------------------------------------------------------
# Wire builders
# ---------------------------------------------------------------------------


class WireBuilderTests(unittest.TestCase):
    def test_stage_ready_and_complete_shapes(self):
        self.assertEqual(rt.build_stage_ready("img"),
                         {"type": "stage_ready", "from_stage": "img"})
        ok = rt.build_complete("img", "r1", True, result={"k": 1})
        self.assertEqual(ok["type"], "complete")
        self.assertTrue(ok["success"])
        self.assertEqual(ok["result"], {"k": 1})
        err = rt.build_error_complete("img", "r2", "boom")
        self.assertFalse(err["success"])
        self.assertEqual(err["error"], "boom")
        self.assertEqual(err["result"], {})
        delta = rt.build_stream_delta("img", "r3", {"text": "x"})
        self.assertEqual(delta["type"], "stream")
        self.assertEqual(delta["chunk"], {"text": "x"})

    @unittest.skipUnless(msgpack is not None, "msgpack required")
    def test_pack_unpack_roundtrip_preserves_binary(self):
        frame = rt.build_complete("img", "r", True, result={"data": b"\x00\x01"})
        restored = rt.unpack_message(rt.pack_message(frame))
        self.assertEqual(restored["result"]["data"], b"\x00\x01")


# ---------------------------------------------------------------------------
# ZMQ socket loop: heartbeat, clean shutdown, submit/abort and control_reload 2PC
# ---------------------------------------------------------------------------


class StubBackend:
    model_id = "stub"
    revision = "UNKNOWN"

    def __init__(self):
        self.loaded = threading.Event()
        self.closed = 0

    def load(self):
        self.loaded.set()

    def close(self):
        self.closed += 1


class EchoServer(rt.ExternalStageServer):
    """Minimal concrete stage: answers every submit with a terminal complete."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = []

    def process(self, message, abort_flag):
        request_id = message["request_id"]
        self.seen.append(request_id)
        if abort_flag.is_set():
            return
        self.emit(rt.build_complete(self.name, request_id, True,
                                    result={"echo": request_id}))


@unittest.skipUnless(HAS_ZMQ, "pyzmq and msgpack required for socket tests")
class SocketLoopTests(unittest.TestCase):
    def _start(self, heartbeat_s=0.05):
        recv_ep, done_ep, abort_ep = (free_tcp_endpoint() for _ in range(3))
        ctx = zmq.Context()
        done = ctx.socket(zmq.PULL)
        done.LINGER = 0
        done.RCVTIMEO = 5000
        done.bind(done_ep)
        abort_pub = ctx.socket(zmq.PUB)
        abort_pub.LINGER = 0
        abort_pub.bind(abort_ep)
        stage = EchoServer(
            "rt", recv_ep, done_ep, abort_ep, backend=StubBackend(),
            heartbeat_s=heartbeat_s)
        stage.start()
        thread = threading.Thread(target=stage.run, daemon=True)
        thread.start()
        push = ctx.socket(zmq.PUSH)
        push.LINGER = 0
        push.connect(recv_ep)
        # Wait for the first stage_ready before returning.
        ready = rt.unpack_message(done.recv())
        self.assertEqual(ready, {"type": "stage_ready", "from_stage": "rt"})
        time.sleep(0.05)  # allow SUB subscription propagation
        return stage, thread, ctx, done, abort_pub, push

    def _stop(self, stage, thread, ctx, done, abort_pub, push):
        if thread.is_alive():
            try:
                push.send(rt.pack_message({"type": "shutdown"}), zmq.NOBLOCK)
            except Exception:
                stage.running = False
            thread.join(timeout=5)
        for sock in (push, abort_pub, done):
            sock.close(linger=0)
        ctx.term()
        stage.close()

    def test_backend_loads_and_heartbeats_periodically(self):
        stage, thread, ctx, done, abort_pub, push = self._start()
        try:
            self.assertTrue(stage.backend.loaded.wait(timeout=2))
            done.RCVTIMEO = 200
            heartbeats = 0
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and heartbeats < 3:
                try:
                    frame = rt.unpack_message(done.recv())
                    if frame.get("type") == "stage_ready":
                        heartbeats += 1
                except zmq.Again:
                    pass
            self.assertGreaterEqual(heartbeats, 3)
        finally:
            self._stop(stage, thread, ctx, done, abort_pub, push)

    def test_submit_returns_complete_and_shutdown_is_clean(self):
        stage, thread, ctx, done, abort_pub, push = self._start()
        try:
            push.send(rt.pack_message({
                "type": "submit", "request_id": "req-1",
                "data": {"request": {"inputs": {}}}}))
            deadline = time.monotonic() + 5
            complete = None
            done.RCVTIMEO = 200
            while time.monotonic() < deadline:
                try:
                    frame = rt.unpack_message(done.recv())
                except zmq.Again:
                    continue
                if frame.get("type") == "complete":
                    complete = frame
                    break
            self.assertIsNotNone(complete)
            self.assertEqual(complete["request_id"], "req-1")
            self.assertTrue(complete["success"])
            self.assertEqual(stage.seen, ["req-1"])

            push.send(rt.pack_message({"type": "shutdown"}))
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
            self.assertFalse(stage.running)
            self.assertGreaterEqual(stage.backend.closed, 1)
        finally:
            if thread.is_alive():
                self._stop(stage, thread, ctx, done, abort_pub, push)
            else:
                for sock in (push, abort_pub, done):
                    sock.close(linger=0)
                ctx.term()

    def test_abort_before_submit_suppresses_completion(self):
        stage, thread, ctx, done, abort_pub, push = self._start()
        try:
            push.send(rt.pack_message(
                {"type": "abort", "request_id": "doomed"}))
            push.send(rt.pack_message({
                "type": "submit", "request_id": "doomed",
                "data": {"request": {"inputs": {}}}}))
            deadline = time.monotonic() + 1.0
            while "doomed" not in stage.seen and time.monotonic() < deadline \
                    and stage.pending:
                time.sleep(0.01)
            time.sleep(0.1)
            # The tombstone must stop the submit ever reaching process().
            self.assertNotIn("doomed", stage.seen)
            # Drain the completion socket for a fixed window. Heartbeats keep
            # arriving, so the bound is a deadline, not a recv timeout.
            done.RCVTIMEO = 100
            saw_complete = False
            window_end = time.monotonic() + 0.4
            while time.monotonic() < window_end:
                try:
                    frame = rt.unpack_message(done.recv())
                except zmq.Again:
                    continue
                if frame.get("type") == "complete" \
                        and frame.get("request_id") == "doomed":
                    saw_complete = True
            self.assertFalse(saw_complete)
        finally:
            self._stop(stage, thread, ctx, done, abort_pub, push)

    def test_control_reload_two_phase_commit(self):
        from umminfer_hot_reload import (
            ReloadableLogicUnit, StageStateHolder)

        stage, thread, ctx, done, abort_pub, push = self._start()
        import hashlib
        import shutil
        tmp = tempfile.mkdtemp(prefix="rt-reload-")
        try:
            logic = ReloadableLogicUnit(
                name="rt:hook", initial_handler=lambda state, request: request)
            holder = StageStateHolder(weights=stage.backend)
            stage.enable_reload(logic, holder)

            hook = Path(tmp) / "hook.py"
            hook.write_text(
                "def run_inference(state, request):\n    return request\n",
                encoding="utf-8")
            sha = hashlib.sha256(hook.read_bytes()).hexdigest()
            tx = "tx-rt-1"
            push.send(rt.pack_message({
                "type": "control_reload", "tx_id": tx, "phase": "prepare",
                "module_path": str(hook), "expected_sha256": sha,
                "rung": 2}))
            push.send(rt.pack_message({
                "type": "control_reload", "tx_id": tx, "phase": "commit",
                "target_incarnation": 2}))

            acks = []
            deadline = time.monotonic() + 5
            done.RCVTIMEO = 200
            while len(acks) < 2 and time.monotonic() < deadline:
                try:
                    frame = rt.unpack_message(done.recv())
                except zmq.Again:
                    continue
                if frame.get("type") == "control_reload_ack" \
                        and frame.get("tx_id") == tx:
                    acks.append(frame)
            self.assertEqual(len(acks), 2)
            self.assertEqual({a["phase"] for a in acks}, {"prepare", "commit"})
            self.assertTrue(all(a["ok"] for a in acks), acks)
            self.assertEqual(stage.reload_logic.incarnation, 2)
            # State holder identity and resident weights are preserved.
            self.assertIs(stage.state_holder, holder)
            self.assertIs(stage.state_holder.weights, stage.backend)
        finally:
            # Keep the candidate file until both acks are observed; the PREPARE
            # drain reads it asynchronously on the stage control thread.
            shutil.rmtree(tmp, ignore_errors=True)
            self._stop(stage, thread, ctx, done, abort_pub, push)


if __name__ == "__main__":
    unittest.main(verbosity=2)
