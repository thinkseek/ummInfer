#!/usr/bin/env python3
"""P2 hot-reload framework tests: state/logic separation and 2PC barrier.

Covers the six required areas:

1. Dependency graph -> L0..L4 ladder derivation and fail-closed L4 refusal.
2. Live Python module file hot-swap through ReloadableLogicUnit with strict
   state-holder identity and incarnation 1 -> 2.
3. Fault injection and atomic rollback (bad syntax / wrong SHA / bad contract).
4. Drain barrier concurrency: PREPARE waits for an active request.
5. Multi-participant 2PC atomicity: one rejection broadcasts ABORT to all.
6. Real ZeroMQ + MessagePack control_reload round-trip against both
   H3ImageStage and Inkling2Stage stubs (gated like the stage transport tests;
   UMMINFER_STRICT_SOCKET_TESTS=1 makes a missing pyzmq a hard failure).

Everything is CPU-only and deterministic; no torch, GPU or model weights.
"""

import hashlib
from pathlib import Path
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import umminfer_hot_reload as hr  # noqa: E402
import umminfer_flux2_stage as flux  # noqa: E402
import umminfer_h3_image_stage as h3  # noqa: E402
import umminfer_inkling2_stage as ink  # noqa: E402

try:
    import msgpack  # noqa: F401
    import zmq
    HAS_ZMQ = True
except ImportError:
    HAS_ZMQ = False

if os.environ.get("UMMINFER_STRICT_SOCKET_TESTS") == "1" and not HAS_ZMQ:
    raise RuntimeError(
        "UMMINFER_STRICT_SOCKET_TESTS=1 requires pyzmq and msgpack")


# ---------------------------------------------------------------------------
# Candidate module sources
# ---------------------------------------------------------------------------

HOOK_V1_SOURCE = """
def run_inference(state, request):
    return "v1:" + str(request)
"""

HOOK_V2_SOURCE = """
def run_inference(state, request):
    return "v2:" + str(request)
"""

BAD_SYNTAX_SOURCE = """
def run_inference(state, request):
    this is not valid python !!!
"""

H3_HOOK_V2_SOURCE = '''
import dataclasses

MARKER = "__P2_H3_V2__"


def run_inference(state, request):
    return dataclasses.replace(request, prompt=request.prompt + MARKER)
'''

INK_HOOK_V2_SOURCE = '''
import dataclasses

MARKER = "__P2_INK_V2__"


def run_inference(state, request):
    messages = []
    for message in request.messages:
        message = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [
                dict(part, text=part["text"] + MARKER)
                if part.get("type") == "text" else part
                for part in content
            ]
        messages.append(message)
    return dataclasses.replace(request, messages=tuple(messages))
'''

HOOK_CLASS_SOURCE = """
class LogicHook:
    def __call__(self, state, request):
        return "hook-class:" + str(request)
"""


# ---------------------------------------------------------------------------
# Shared stubs and message builders
# ---------------------------------------------------------------------------

class P2H3StubBackend:
    """Deterministic H3 backend: records requests and returns a tiny PNG."""

    align = 16
    model_id = "p2-h3-stub"
    revision = "UNKNOWN"
    backend_name = "p2-h3-stub"

    def __init__(self):
        self.calls = []
        self.closed = 0

    def load(self):
        return None

    def close(self):
        self.closed += 1

    def generate(self, req, abort_flag):
        self.calls.append(req)
        png = flux.encode_png(
            req.width, req.height, bytes([7]) * req.width * req.height * 3)
        return flux.Flux2Result(
            png_bytes=png, width=req.width, height=req.height,
            steps=req.steps, seed=req.seed if req.seed is not None else 7,
            model=self.model_id, revision=self.revision,
            backend=self.backend_name, elapsed_s=0.001, denoise_ms=0.5)


class P2InkStubBackend:
    """Deterministic Inkling backend that echoes the canonical prompt text."""

    backend_name = "p2-ink-stub"
    model_id = "p2-ink-stub"
    revision = "UNKNOWN"

    def __init__(self):
        self.calls = []
        self.closed = 0

    def load(self):
        return None

    def close(self):
        self.closed += 1

    def stream(self, request, abort_flag):
        self.calls.append(request)
        texts = []
        for message in request.messages:
            content = message.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                texts.extend(
                    part.get("text", "") for part in content
                    if isinstance(part, dict) and part.get("type") == "text")
        echo = "ECHO:" + "|".join(texts)
        yield ink.InklingEvent(
            text=echo, finish_reason="stop",
            generated_tokens=max(1, len(echo)), prompt_tokens=3)


def h3_submit(request_id, prompt, seed=42):
    return {
        "type": "submit", "request_id": request_id,
        "data": {"request": {"inputs": {
            "prompt": prompt, "size": "256x256", "seed": seed}}},
    }


def ink_submit(request_id, text):
    return {
        "type": "submit", "request_id": request_id,
        "data": {"request": {"inputs": {
            "messages": [{"role": "user", "content": text}]}}},
    }


def control_msg(tx_id, phase, module_path=None, expected_sha256=None,
                target_incarnation=None, rung=2):
    msg = {"type": "control_reload", "tx_id": tx_id, "phase": phase,
           "rung": rung}
    if module_path is not None:
        msg["module_path"] = str(module_path)
    if expected_sha256 is not None:
        msg["expected_sha256"] = expected_sha256
    if target_incarnation is not None:
        msg["target_incarnation"] = target_incarnation
    return msg


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def free_tcp_endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{sock.getsockname()[1]}"


def wait_frame(sock, match, timeout=5.0):
    deadline = time.monotonic() + timeout
    sock.RCVTIMEO = 200
    while time.monotonic() < deadline:
        try:
            msg = h3.unpack_message(sock.recv())
        except zmq.Again:
            continue
        if match(msg):
            return msg
    raise AssertionError(f"no matching frame within {timeout}s")


# Generous readiness bound for threads on a heavily oversubscribed CI/SM90
# host; the negative 0.2s wait in the drain test stays short and deterministic.
READY_TIMEOUT_S = 5.0


# ---------------------------------------------------------------------------
# 1. Dependency graph and five-rung ladder
# ---------------------------------------------------------------------------

def build_ladder_graph():
    return hr.DependencyGraph([
        hr.UnitSpec("cfg_threshold", kind="config",
                    rung_on_change=hr.ActionRung.L0_CONFIG),
        hr.UnitSpec("policy_logic", kind="logic",
                    rung_on_change=hr.ActionRung.L2_LOGIC_RELOAD,
                    dependencies=(hr.Edge(hr.EdgeKind.DATA, "cfg_threshold"),)),
        hr.UnitSpec("outer_logic", kind="logic",
                    rung_on_change=hr.ActionRung.L2_LOGIC_RELOAD,
                    dependencies=(hr.Edge(hr.EdgeKind.CALL, "policy_logic"),)),
        hr.UnitSpec("control_handler", kind="logic",
                    rung_on_change=hr.ActionRung.L1_CONTROL_PLANE),
        hr.UnitSpec("native_kernel", kind="logic",
                    rung_on_change=hr.ActionRung.L3_NATIVE_KERNEL),
        hr.UnitSpec("weights_state", kind="state",
                    rung_on_change=hr.ActionRung.L4_COLD_RESTART),
        hr.UnitSpec("kv_layout", kind="state",
                    rung_on_change=hr.ActionRung.L4_COLD_RESTART),
        hr.UnitSpec("graph_layout_policy", kind="config",
                    rung_on_change=hr.ActionRung.L0_CONFIG,
                    dependencies=(hr.Edge(hr.EdgeKind.LAYOUT, "kv_layout"),)),
        hr.UnitSpec("image_state", kind="state",
                    rung_on_change=hr.ActionRung.L4_COLD_RESTART),
        hr.UnitSpec("image_prompt_hook", kind="logic",
                    rung_on_change=hr.ActionRung.L2_LOGIC_RELOAD,
                    dependencies=(hr.Edge(hr.EdgeKind.DATA, "image_state"),)),
    ])


class DependencyGraphLadderTests(unittest.TestCase):
    def setUp(self):
        self.graph = build_ladder_graph()

    def test_l0_config_snapshot_no_drain(self):
        plan = self.graph.plan_reload(["cfg_threshold"])
        self.assertEqual(plan.rung, hr.ActionRung.L0_CONFIG)
        self.assertTrue(plan.can_hot_reload)
        self.assertFalse(plan.requires_drain)
        self.assertFalse(plan.requires_graph_recapture)
        # Transitive reverse closure: policy_logic and outer_logic consume
        # the config; the changed unit itself is included.
        self.assertEqual(
            plan.affected_units,
            ("cfg_threshold", "outer_logic", "policy_logic"))
        self.assertEqual(plan.changed_units, ("cfg_threshold",))
        self.assertRegex(plan.plan_sha256, r"^[0-9a-f]{64}$")

    def test_l1_control_plane_requires_drain(self):
        plan = self.graph.plan_reload(["control_handler"])
        self.assertEqual(plan.rung, hr.ActionRung.L1_CONTROL_PLANE)
        self.assertTrue(plan.can_hot_reload)
        self.assertTrue(plan.requires_drain)
        self.assertFalse(plan.requires_graph_recapture)

    def test_l2_logic_reload_requires_drain_only(self):
        plan = self.graph.plan_reload(["policy_logic"])
        self.assertEqual(plan.rung, hr.ActionRung.L2_LOGIC_RELOAD)
        self.assertTrue(plan.can_hot_reload)
        self.assertTrue(plan.requires_drain)
        self.assertFalse(plan.requires_graph_recapture)
        self.assertEqual(plan.affected_units,
                         ("outer_logic", "policy_logic"))

    def test_l3_native_kernel_requires_graph_recapture(self):
        plan = self.graph.plan_reload(["native_kernel"])
        self.assertEqual(plan.rung, hr.ActionRung.L3_NATIVE_KERNEL)
        self.assertTrue(plan.requires_drain)
        self.assertTrue(plan.requires_graph_recapture)

    def test_l4_state_unit_refused_fail_closed(self):
        plan = self.graph.plan_reload(["weights_state"])
        self.assertEqual(plan.rung, hr.ActionRung.L4_COLD_RESTART)
        self.assertFalse(plan.can_hot_reload)
        self.assertEqual(plan.reason, "cold_restart_required")
        self.assertFalse(plan.requires_drain)
        self.assertIn("state_unit_touched:weights_state", plan.escalations)

    def test_l4_layout_edge_refused_fail_closed(self):
        plan = self.graph.plan_reload(["graph_layout_policy"])
        self.assertEqual(plan.rung, hr.ActionRung.L4_COLD_RESTART)
        self.assertFalse(plan.can_hot_reload)
        self.assertEqual(plan.reason, "cold_restart_required")
        self.assertTrue(any(
            e.startswith("layout_edge_touched:graph_layout_policy->kv_layout")
            for e in plan.escalations))

    def test_stage_style_state_logic_graph_stays_l2(self):
        # The logic unit has a forward DATA edge to the resident state unit;
        # reloading only the logic must stay hot and keep the state out of
        # the reload closure.
        plan = self.graph.plan_reload(["image_prompt_hook"])
        self.assertEqual(plan.rung, hr.ActionRung.L2_LOGIC_RELOAD)
        self.assertTrue(plan.can_hot_reload)
        self.assertEqual(plan.affected_units, ("image_prompt_hook",))
        self.assertTrue(plan.requires_drain)

    def test_plan_sha_deterministic_and_order_independent(self):
        first = self.graph.plan_reload(["cfg_threshold", "control_handler"])
        second = self.graph.plan_reload(["control_handler", "cfg_threshold"])
        self.assertEqual(first.plan_sha256, second.plan_sha256)
        other = self.graph.plan_reload(["cfg_threshold"])
        self.assertNotEqual(first.plan_sha256, other.plan_sha256)

    def test_unknown_changed_unit_rejected(self):
        with self.assertRaises(ValueError):
            self.graph.plan_reload(["does_not_exist"])

    def test_l4_rung_on_nonstate_unit_is_still_refused(self):
        # An ABI-major-style logic unit carries rung L4 without kind="state"
        # or a LAYOUT edge; the plan invariant must still fail closed.
        graph = hr.DependencyGraph([hr.UnitSpec(
            "abi_logic", kind="logic",
            rung_on_change=hr.ActionRung.L4_COLD_RESTART)])
        plan = graph.plan_reload(["abi_logic"])
        self.assertEqual(plan.rung, hr.ActionRung.L4_COLD_RESTART)
        self.assertFalse(plan.can_hot_reload)
        self.assertEqual(plan.reason, "cold_restart_required")
        self.assertFalse(plan.requires_drain)
        self.assertFalse(plan.requires_graph_recapture)
        self.assertIn("rung_on_change_requires_cold_restart",
                      plan.escalations)


# ---------------------------------------------------------------------------
# 2. Live module file hot-swap and strict state identity
# ---------------------------------------------------------------------------

class LogicHotSwapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hr-p2-swap-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.module_path = self.dir / "hook.py"
        self.module_path.write_text(HOOK_V1_SOURCE, encoding="utf-8")

    def make_unit(self, initial_handler=None):
        holder = hr.StageStateHolder(weights=SimpleNamespace(weights_marker=1),
                                     device="cpu", metadata={"stage": "test"})
        unit = hr.ReloadableLogicUnit(
            name="test_hook", entry_symbol="run_inference",
            initial_handler=initial_handler)
        return holder, unit

    def test_file_hot_swap_preserves_state_and_advances_incarnation(self):
        v1_handler = hr.ReloadableLogicUnit.load_entry_handler(
            self.module_path, "run_inference")
        holder, unit = self.make_unit(initial_handler=v1_handler)
        state_id_before = holder.state_id
        weights_id_before = id(holder.weights)
        weights_obj_before = holder.weights

        self.assertEqual(unit.incarnation, 1)
        self.assertEqual(unit.invoke(holder, "request-1"), "v1:request-1")

        # Overwrite the same module file with the v2 implementation. The
        # equal-length rapid overwrite is the stale-__pycache__ condition the
        # loader's direct byte compile must survive.
        self.module_path.write_text(HOOK_V2_SOURCE, encoding="utf-8")
        digest = sha256_file(self.module_path)
        info = unit.stage_candidate(
            self.module_path, expected_sha256=digest)
        self.assertEqual(info["target_incarnation"], 2)
        # Staging must not change the active handler or incarnation.
        self.assertEqual(unit.incarnation, 1)
        self.assertEqual(unit.invoke(holder, "request-staged"),
                         "v1:request-staged")

        new_incarnation = unit.commit_staged()
        self.assertEqual(new_incarnation, 2)
        self.assertEqual(unit.incarnation, 2)
        self.assertEqual(unit.invoke(holder, "request-2"), "v2:request-2")

        # The resident holder and its weights object are strictly identical.
        self.assertEqual(holder.state_id, state_id_before)
        self.assertEqual(holder.state_layout_epoch, 0)
        self.assertIs(holder.weights, weights_obj_before)
        self.assertEqual(id(holder.weights), weights_id_before)
        # The pre-swap v1 handler keeps its own module globals and still
        # serves v1 after the active pointer moved to v2.
        self.assertEqual(v1_handler(holder, "old-closure"),
                         "v1:old-closure")

    def test_wrong_sha_rejected_and_v1_serves(self):
        v1_handler = hr.ReloadableLogicUnit.load_entry_handler(
            self.module_path, "run_inference")
        holder, unit = self.make_unit(initial_handler=v1_handler)
        with self.assertRaises(hr.CandidateRejected):
            unit.stage_candidate(self.module_path,
                                 expected_sha256="0" * 64)
        self.assertEqual(unit.incarnation, 1)
        self.assertEqual(unit.invoke(holder, "q"), "v1:q")
        self.assertEqual(unit.abort_staged(), 1)
        self.assertEqual(unit.invoke(holder, "q"), "v1:q")

    def test_logic_hook_class_entry_symbol(self):
        class_path = self.dir / "hook_class.py"
        class_path.write_text(HOOK_CLASS_SOURCE, encoding="utf-8")
        holder = hr.StageStateHolder(weights=object())
        unit = hr.ReloadableLogicUnit(
            name="class_hook", entry_symbol="LogicHook",
            initial_handler=lambda state, request: "builtin")
        info = unit.stage_candidate(class_path)
        self.assertEqual(info["target_incarnation"], 2)
        unit.commit_staged()
        self.assertEqual(unit.invoke(holder, "x"), "hook-class:x")


# ---------------------------------------------------------------------------
# 3. Fault injection and atomic rollback
# ---------------------------------------------------------------------------

class FaultInjectionRollbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hr-p2-fault-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.good = self.dir / "good.py"
        self.good.write_text(HOOK_V2_SOURCE, encoding="utf-8")
        self.bad_syntax = self.dir / "bad_syntax.py"
        self.bad_syntax.write_text(BAD_SYNTAX_SOURCE, encoding="utf-8")

    def _participant(self):
        holder = hr.StageStateHolder(weights=object())
        unit = hr.ReloadableLogicUnit(
            name="fault_hook", entry_symbol="run_inference",
            initial_handler=lambda state, request: "v1")
        participant = hr.StageReloadParticipant(
            name="fault-stage", logic_unit=unit, state_holder=holder,
            drain_timeout_s=5.0)
        return holder, unit, participant

    def test_bad_syntax_prepare_rejects_and_abort_keeps_v1(self):
        holder, unit, participant = self._participant()
        ack = participant.handle_control_reload(control_msg(
            "tx-syntax", "prepare", self.bad_syntax,
            expected_sha256=sha256_file(self.bad_syntax)))
        self.assertFalse(ack["ok"])
        self.assertIn("failed to import", ack["error"])
        self.assertEqual(ack["incarnation"], 1)
        self.assertEqual(unit.incarnation, 1)

        abort_ack = participant.handle_control_reload(
            control_msg("tx-syntax", "abort"))
        self.assertTrue(abort_ack["ok"])
        self.assertEqual(abort_ack["phase"], "abort")
        self.assertEqual(unit.invoke(holder, "q"), "v1")
        # ABORT is idempotent.
        again = participant.handle_control_reload(
            control_msg("tx-syntax", "abort"))
        self.assertTrue(again["ok"])
        self.assertEqual(unit.incarnation, 1)

    def test_wrong_sha_prepare_rejects(self):
        holder, unit, participant = self._participant()
        ack = participant.handle_control_reload(control_msg(
            "tx-sha", "prepare", self.good, expected_sha256="f" * 64))
        self.assertFalse(ack["ok"])
        self.assertIn("sha256 mismatch", ack["error"])
        self.assertEqual(unit.incarnation, 1)
        self.assertEqual(unit.invoke(holder, "q"), "v1")

    def test_failing_contract_validator_rejects(self):
        holder, unit = self._participant()[:2]

        def bad_validator(module):
            raise RuntimeError("contract signature mismatch")

        with self.assertRaises(hr.CandidateRejected) as ctx:
            unit.stage_candidate(self.good, contract_validator=bad_validator)
        self.assertIn("contract validator rejected", str(ctx.exception))
        self.assertEqual(unit.incarnation, 1)
        self.assertEqual(unit.invoke(holder, "q"), "v1")

    def test_successful_prepare_then_abort_discards_candidate(self):
        holder, unit, participant = self._participant()
        digest = sha256_file(self.good)
        prep = participant.handle_control_reload(control_msg(
            "tx-abort", "prepare", self.good, digest, target_incarnation=2))
        self.assertTrue(prep["ok"], prep)
        self.assertEqual(prep["incarnation"], 1)  # active still v1
        abort = participant.handle_control_reload(
            control_msg("tx-abort", "abort"))
        self.assertTrue(abort["ok"])
        self.assertEqual(unit.incarnation, 1)
        self.assertEqual(unit.invoke(holder, "q"), "v1")

    def test_commit_without_prepare_is_rejected(self):
        _holder, unit, participant = self._participant()
        ack = participant.handle_control_reload(
            control_msg("tx-ghost", "commit", target_incarnation=2))
        self.assertFalse(ack["ok"])
        self.assertIn("no matching PREPARE", ack["error"])
        self.assertEqual(unit.incarnation, 1)

    def test_participant_refuses_l4_before_candidate_or_drain(self):
        _holder, unit, participant = self._participant()
        ack = participant.handle_control_reload(control_msg(
            "tx-l4p", "prepare", self.good, sha256_file(self.good), 2,
            rung=hr.ActionRung.L4_COLD_RESTART))
        self.assertFalse(ack["ok"])
        self.assertEqual(ack["error"], "cold_restart_required")
        self.assertEqual(ack["incarnation"], 1)
        self.assertEqual(unit.incarnation, 1)

    def test_prepare_requires_nonempty_sha_pin(self):
        _holder, unit, participant = self._participant()
        ack = participant.handle_control_reload(
            control_msg("tx-nosha", "prepare", self.good))
        self.assertFalse(ack["ok"])
        self.assertIn("expected_sha256", ack["error"])
        self.assertEqual(unit.incarnation, 1)
        # A wrongly typed pin fails closed too.
        bad = participant.handle_control_reload({
            "type": "control_reload", "tx_id": "tx-badsha",
            "phase": "prepare", "module_path": str(self.good),
            "expected_sha256": 12345, "rung": 2})
        self.assertFalse(bad["ok"])
        self.assertIn("expected_sha256", bad["error"])


# ---------------------------------------------------------------------------
# 4. Drain barrier concurrency
# ---------------------------------------------------------------------------

class DrainBarrierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hr-p2-drain-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.module_path = self.dir / "hook.py"
        self.module_path.write_text(HOOK_V2_SOURCE, encoding="utf-8")

    def _participant(self, drain_timeout_s=5.0):
        holder = hr.StageStateHolder(weights=object())
        unit = hr.ReloadableLogicUnit(
            name="drain_hook", entry_symbol="run_inference",
            initial_handler=lambda state, request: "v1:" + str(request))
        participant = hr.StageReloadParticipant(
            name="drain-stage", logic_unit=unit, state_holder=holder,
            drain_timeout_s=drain_timeout_s)
        return holder, unit, participant

    def test_prepare_blocks_until_active_request_finishes(self):
        holder, unit, participant = self._participant()
        digest = sha256_file(self.module_path)

        entered = threading.Event()
        release = threading.Event()
        worker_errors = []

        def slow_request():
            try:
                with participant.inference_guard():
                    entered.set()
                    if not release.wait(timeout=READY_TIMEOUT_S):
                        worker_errors.append("slow request release timeout")
            except Exception as exc:  # pragma: no cover
                worker_errors.append(repr(exc))

        worker = threading.Thread(target=slow_request, daemon=True)
        worker.start()
        preparer = None
        prepare_done = threading.Event()
        prepare_result = {}
        try:
            self.assertTrue(entered.wait(timeout=READY_TIMEOUT_S))
            self.assertEqual(participant.inflight, 1)

            def run_prepare():
                try:
                    prepare_result["ack"] = participant.handle_control_reload(
                        control_msg("tx-drain", "prepare", self.module_path,
                                    digest, target_incarnation=2))
                except Exception as exc:  # pragma: no cover
                    prepare_result["exc"] = exc
                finally:
                    prepare_done.set()

            preparer = threading.Thread(target=run_prepare, daemon=True)
            preparer.start()
            # PREPARE reaches the drain wait while the slow request is active.
            self.assertTrue(
                participant.drain_active.wait(timeout=READY_TIMEOUT_S))
            # It must not complete while the request is still inside the guard.
            self.assertFalse(prepare_done.wait(timeout=0.2))
            self.assertEqual(unit.incarnation, 1)
        finally:
            # Release the slow request even if an assertion above failed.
            release.set()
            worker.join(timeout=READY_TIMEOUT_S)
            if preparer is not None:
                prepare_done.wait(timeout=READY_TIMEOUT_S)
                preparer.join(timeout=READY_TIMEOUT_S)

        self.assertFalse(worker.is_alive())
        self.assertEqual(worker_errors, [])
        self.assertTrue(prepare_done.is_set())

        prep_ack = prepare_result.get("ack")
        self.assertIsNotNone(prep_ack, prepare_result)
        self.assertTrue(prep_ack["ok"], prep_ack)
        self.assertEqual(prep_ack["phase"], "prepare")
        self.assertEqual(unit.incarnation, 1)

        commit_ack = participant.handle_control_reload(
            control_msg("tx-drain", "commit", target_incarnation=2))
        self.assertTrue(commit_ack["ok"], commit_ack)
        self.assertEqual(commit_ack["incarnation"], 2)
        self.assertEqual(unit.invoke(holder, "next"), "v2:next")
        self.assertEqual(participant.inflight, 0)

    def test_drain_tick_is_invoked_while_waiting(self):
        _holder, _unit, participant = self._participant()
        ticks = []
        participant.drain_tick = lambda: ticks.append(1)
        entered = threading.Event()
        release = threading.Event()

        def slow_request():
            with participant.inference_guard():
                entered.set()
                release.wait(timeout=READY_TIMEOUT_S)

        worker = threading.Thread(target=slow_request, daemon=True)
        worker.start()
        prepare_done = threading.Event()

        def run_prepare():
            participant.handle_control_reload(control_msg(
                "tx-tick", "prepare", self.module_path,
                sha256_file(self.module_path), target_incarnation=2))
            prepare_done.set()

        preparer = threading.Thread(target=run_prepare, daemon=True)
        preparer.start()
        try:
            self.assertTrue(entered.wait(timeout=READY_TIMEOUT_S))
            self.assertTrue(
                participant.drain_active.wait(timeout=READY_TIMEOUT_S))
            deadline = time.monotonic() + 2.0
            while not ticks and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreater(len(ticks), 0)
        finally:
            release.set()
            worker.join(timeout=READY_TIMEOUT_S)
            prepare_done.wait(timeout=READY_TIMEOUT_S)
            preparer.join(timeout=READY_TIMEOUT_S)
        self.assertTrue(prepare_done.is_set())

    def test_drain_timeout_fails_closed_and_keeps_v1(self):
        holder, unit, participant = self._participant(drain_timeout_s=0.1)
        entered = threading.Event()
        release = threading.Event()

        def slow_request():
            with participant.inference_guard():
                entered.set()
                release.wait(timeout=5.0)

        worker = threading.Thread(target=slow_request, daemon=True)
        worker.start()
        self.assertTrue(entered.wait(timeout=READY_TIMEOUT_S))
        try:
            ack = participant.handle_control_reload(control_msg(
                "tx-timeout", "prepare", self.module_path,
                sha256_file(self.module_path), target_incarnation=2))
            self.assertFalse(ack["ok"])
            self.assertIn("drain_timeout", ack["error"])
            self.assertEqual(unit.incarnation, 1)
            self.assertEqual(unit.invoke(holder, "q"), "v1:q")
        finally:
            release.set()
            worker.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 5. Multi-participant 2PC atomicity
# ---------------------------------------------------------------------------

class MultiParticipantTwoPCTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hr-p2-2pc-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.module_path = self.dir / "hook.py"
        self.module_path.write_text(HOOK_V2_SOURCE, encoding="utf-8")
        self.digest = sha256_file(self.module_path)

    def _participants(self, reject_contract=False):
        participants = []
        for index in range(3):
            holder = hr.StageStateHolder(
                weights=SimpleNamespace(backend_id=index))
            validator = None
            if reject_contract and index == 2:
                def validator(module, _index=index):
                    raise RuntimeError(f"participant {_index} contract reject")
            unit = hr.ReloadableLogicUnit(
                name=f"unit-{index}", entry_symbol="run_inference",
                initial_handler=lambda state, request, i=index: f"v1-p{i}",
                contract_validator=validator)
            participants.append(hr.StageReloadParticipant(
                name=f"participant-{index}", logic_unit=unit,
                state_holder=holder, drain_timeout_s=5.0))
        return participants

    def test_one_rejection_aborts_all_three(self):
        participants = self._participants(reject_contract=True)
        coordinator = hr.TwoRoundReloadCoordinator(participants)
        receipt = coordinator.execute(
            module_path=self.module_path, expected_sha256=self.digest,
            target_incarnation=2, tx_id="tx-2pc-fail")

        self.assertEqual(receipt.status, "aborted")
        self.assertEqual(receipt.reason, "prepare_rejected")
        self.assertEqual(receipt.tx_id, "tx-2pc-fail")
        self.assertEqual(len(receipt.participants), 3)
        self.assertTrue(receipt.weights_preserved)

        for index, participant in enumerate(participants):
            self.assertEqual(participant.logic.incarnation, 1,
                             f"participant {index} incarnation moved")
            self.assertEqual(
                participant.logic.invoke(participant.state_holder, "q"),
                f"v1-p{index}")
            entry = receipt.participants[index]
            self.assertEqual(entry["name"], f"participant-{index}")
            self.assertIn("prepare", entry)
            self.assertIn("abort", entry)
            abort_ack = entry["abort"]
            self.assertEqual(abort_ack["phase"], "abort")
            self.assertTrue(abort_ack["ok"])
            self.assertTrue(abort_ack["weights_preserved"])

        # The rejecting participant's PREPARE ack carries the contract error.
        self.assertFalse(receipt.participants[2]["prepare"]["ok"])
        self.assertIn("contract",
                      receipt.participants[2]["prepare"]["error"])
        # The two prepared participants saw PREPARE_OK before the abort.
        self.assertTrue(receipt.participants[0]["prepare"]["ok"])
        self.assertTrue(receipt.participants[1]["prepare"]["ok"])

    def test_all_prepare_commit_commits_all(self):
        participants = self._participants()
        state_ids = [p.state_holder.state_id for p in participants]
        weights_ids = [id(p.state_holder.weights) for p in participants]
        coordinator = hr.TwoRoundReloadCoordinator(participants)
        receipt = coordinator.execute(
            module_path=self.module_path, expected_sha256=self.digest,
            target_incarnation=2, tx_id="tx-2pc-ok")

        self.assertEqual(receipt.status, "committed",
                         [e.get("commit") for e in receipt.participants])
        self.assertEqual(receipt.rung, hr.ActionRung.L2_LOGIC_RELOAD)
        self.assertEqual(receipt.incarnation, 2)
        self.assertTrue(receipt.weights_preserved)
        self.assertGreater(receipt.elapsed_ms, 0.0)
        for index, participant in enumerate(participants):
            self.assertEqual(participant.logic.incarnation, 2)
            self.assertEqual(
                participant.logic.invoke(participant.state_holder, "q"),
                "v2:q")
            self.assertEqual(participant.state_holder.state_id,
                             state_ids[index])
            self.assertEqual(id(participant.state_holder.weights),
                             weights_ids[index])
            self.assertTrue(receipt.participants[index]["commit"]["ok"])

    def test_coordinator_refuses_l4_fail_closed(self):
        participants = self._participants()
        coordinator = hr.TwoRoundReloadCoordinator(participants)
        receipt = coordinator.execute(
            module_path=self.module_path,
            rung=hr.ActionRung.L4_COLD_RESTART, tx_id="tx-l4")
        self.assertEqual(receipt.status, "rejected")
        self.assertEqual(receipt.reason, "cold_restart_required")
        self.assertEqual(receipt.participants, ())
        for participant in participants:
            self.assertEqual(participant.logic.incarnation, 1)

    def test_coordinator_drain_timeout_aborts_all_participants(self):
        participants = self._participants()
        slow_participant = participants[2]
        slow_participant.drain_timeout_s = 0.1
        entered = threading.Event()
        release = threading.Event()

        def slow_request():
            with slow_participant.inference_guard():
                entered.set()
                release.wait(timeout=READY_TIMEOUT_S)

        worker = threading.Thread(target=slow_request, daemon=True)
        worker.start()
        self.assertTrue(entered.wait(timeout=READY_TIMEOUT_S))
        try:
            coordinator = hr.TwoRoundReloadCoordinator(participants)
            receipt = coordinator.execute(
                module_path=self.module_path,
                expected_sha256=self.digest, target_incarnation=2,
                tx_id="tx-drain-2pc")
            self.assertEqual(receipt.status, "aborted")
            self.assertEqual(receipt.reason, "prepare_rejected")
            self.assertFalse(receipt.participants[2]["prepare"]["ok"])
            self.assertIn("drain_timeout",
                          receipt.participants[2]["prepare"]["error"])
            for index, participant in enumerate(participants):
                self.assertEqual(participant.logic.incarnation, 1)
                entry = receipt.participants[index]
                self.assertIn("abort", entry)
                self.assertTrue(entry["abort"]["ok"])
        finally:
            release.set()
            worker.join(timeout=READY_TIMEOUT_S)


# ---------------------------------------------------------------------------
# Transaction ledger: commit idempotency and tx-scoped abort
# ---------------------------------------------------------------------------

class TransactionProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hr-p2-tx-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.module_path = self.dir / "hook.py"
        self.module_path.write_text(HOOK_V2_SOURCE, encoding="utf-8")
        self.digest = sha256_file(self.module_path)

    def _participant(self):
        holder = hr.StageStateHolder(weights=object())
        unit = hr.ReloadableLogicUnit(
            name="proto_hook", entry_symbol="run_inference",
            initial_handler=lambda state, request: "v1:" + str(request))
        return hr.StageReloadParticipant(
            name="proto-stage", logic_unit=unit, state_holder=holder,
            drain_timeout_s=5.0)

    def test_duplicate_commit_replays_recorded_outcome(self):
        participant = self._participant()
        prep = participant.handle_control_reload(control_msg(
            "tx-idem", "prepare", self.module_path, self.digest, 2))
        self.assertTrue(prep["ok"], prep)
        first = participant.handle_control_reload(
            control_msg("tx-idem", "commit", target_incarnation=2))
        self.assertTrue(first["ok"], first)
        self.assertEqual(first["incarnation"], 2)
        # A duplicated COMMIT (ack loss/retry) replays without a second swap.
        second = participant.handle_control_reload(
            control_msg("tx-idem", "commit", target_incarnation=2))
        self.assertTrue(second["ok"], second)
        self.assertEqual(second["incarnation"], 2)
        self.assertEqual(participant.logic.incarnation, 2)
        self.assertEqual(
            participant.logic.invoke(participant.state_holder, "q"),
            "v2:q")

    def test_abort_is_scoped_to_the_prepared_tx(self):
        participant = self._participant()
        prep = participant.handle_control_reload(control_msg(
            "tx-A", "prepare", self.module_path, self.digest, 2))
        self.assertTrue(prep["ok"], prep)
        # An ABORT naming a different live transaction must not destroy tx-A.
        wrong = participant.handle_control_reload(
            control_msg("tx-B", "abort"))
        self.assertFalse(wrong["ok"])
        self.assertIn("does not match", wrong["error"])
        commit = participant.handle_control_reload(
            control_msg("tx-A", "commit", target_incarnation=2))
        self.assertTrue(commit["ok"], commit)
        self.assertEqual(participant.logic.incarnation, 2)
        # ABORT after terminal state stays idempotent and ok.
        again = participant.handle_control_reload(
            control_msg("tx-A", "abort"))
        self.assertTrue(again["ok"])

    def test_duplicate_prepare_replays_prepare_vote(self):
        participant = self._participant()
        first = participant.handle_control_reload(control_msg(
            "tx-dup-prep", "prepare", self.module_path, self.digest, 2))
        second = participant.handle_control_reload(control_msg(
            "tx-dup-prep", "prepare", self.module_path, self.digest, 2))
        self.assertTrue(first["ok"], first)
        self.assertTrue(second["ok"], second)
        commit = participant.handle_control_reload(
            control_msg("tx-dup-prep", "commit", target_incarnation=2))
        self.assertTrue(commit["ok"], commit)
        self.assertEqual(participant.logic.incarnation, 2)


# ---------------------------------------------------------------------------
# Stage wiring without sockets (always runs)
# ---------------------------------------------------------------------------

class StageWiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hr-p2-wire-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_both_stages_construct_stable_holder_and_participant(self):
        h3_stage = h3.H3ImageStage(
            "image", "ipc://unused-recv", "ipc://unused-done",
            "ipc://unused-abort", P2H3StubBackend(),
            default_width=256, default_height=256)
        ink_stage = ink.Inkling2Stage(
            "inkling2", "ipc://unused-recv", "ipc://unused-done",
            "ipc://unused-abort", P2InkStubBackend())
        for stage, expected_state in ((h3_stage, h3_stage.backend),
                                      (ink_stage, ink_stage.backend)):
            self.assertIsInstance(stage.state_holder, hr.StageStateHolder)
            self.assertIs(stage.state_holder.weights, expected_state)
            self.assertIsInstance(stage.reload_logic, hr.ReloadableLogicUnit)
            self.assertIsInstance(stage.reload_participant,
                                  hr.StageReloadParticipant)
            self.assertEqual(stage.reload_logic.incarnation, 1)
            self.assertIs(stage.reload_participant.logic, stage.reload_logic)
            self.assertTrue(
                callable(stage.reload_participant.drain_tick))
            # The abort pump is safe before sockets exist.
            stage.reload_participant.drain_tick()

    def test_h3_in_process_swap_changes_parsed_request(self):
        backend = P2H3StubBackend()
        stage = h3.H3ImageStage(
            "image", "ipc://unused-recv", "ipc://unused-done",
            "ipc://unused-abort", backend,
            default_width=256, default_height=256)
        emitted = []
        stage.emit = emitted.append
        holder_before = stage.state_holder
        state_id = stage.state_holder.state_id
        weights_id = id(backend)

        stage.process(h3_submit("r1", "base-prompt"), threading.Event())
        self.assertTrue(emitted[-1]["success"])
        self.assertEqual(backend.calls[-1].prompt, "base-prompt")

        hook_path = self.dir / "h3_v2.py"
        hook_path.write_text(H3_HOOK_V2_SOURCE, encoding="utf-8")
        digest = sha256_file(hook_path)
        prep = stage.handle_control_reload(control_msg(
            "tx-h3-inproc", "prepare", hook_path, digest, 2))
        self.assertTrue(prep["ok"], prep)
        commit = stage.handle_control_reload(control_msg(
            "tx-h3-inproc", "commit", target_incarnation=2))
        self.assertTrue(commit["ok"], commit)
        self.assertEqual(commit["incarnation"], 2)

        stage.process(h3_submit("r2", "after-prompt"), threading.Event())
        self.assertEqual(backend.calls[-1].prompt,
                         "after-prompt__P2_H3_V2__")
        self.assertIs(stage.state_holder, holder_before)
        self.assertEqual(stage.state_holder.state_id, state_id)
        self.assertEqual(id(stage.state_holder.weights), weights_id)
        self.assertEqual(stage.reload_logic.incarnation, 2)

    def test_h3_bad_arity_module_rejected_at_prepare(self):
        stage = h3.H3ImageStage(
            "image", "ipc://unused-recv", "ipc://unused-done",
            "ipc://unused-abort", P2H3StubBackend(),
            default_width=256, default_height=256)
        bad_path = self.dir / "bad_arity.py"
        bad_path.write_text(
            "def run_inference(state):\n    return 'missing request arg'\n",
            encoding="utf-8")
        ack = stage.handle_control_reload(control_msg(
            "tx-arity", "prepare", bad_path, sha256_file(bad_path), 2))
        self.assertFalse(ack["ok"], ack)
        self.assertIn("positional", ack["error"])
        self.assertEqual(stage.reload_logic.incarnation, 1)
        # The resident stage still serves the identity hook.
        emitted = []
        stage.emit = emitted.append
        stage.process(h3_submit("still-v1", "ok"), threading.Event())
        self.assertTrue(emitted[-1]["success"])
        self.assertEqual(stage.backend.calls[-1].prompt, "ok")

    def test_inkling_in_process_swap_changes_complete_text(self):
        backend = P2InkStubBackend()
        stage = ink.Inkling2Stage(
            "inkling2", "ipc://unused-recv", "ipc://unused-done",
            "ipc://unused-abort", backend, heartbeat_s=0.2)
        emitted = []
        stage.emit = emitted.append
        holder_before = stage.state_holder
        state_id = stage.state_holder.state_id
        weights_id = id(backend)

        stage.process(ink_submit("r1", "base-ink"))
        complete = [m for m in emitted if m["type"] == "complete"][-1]
        self.assertTrue(complete["success"])
        self.assertEqual(complete["result"]["text"], "ECHO:base-ink")

        hook_path = self.dir / "ink_v2.py"
        hook_path.write_text(INK_HOOK_V2_SOURCE, encoding="utf-8")
        digest = sha256_file(hook_path)
        prep = stage.handle_control_reload(control_msg(
            "tx-ink-inproc", "prepare", hook_path, digest, 2))
        self.assertTrue(prep["ok"], prep)
        commit = stage.handle_control_reload(control_msg(
            "tx-ink-inproc", "commit", target_incarnation=2))
        self.assertTrue(commit["ok"], commit)
        self.assertEqual(commit["incarnation"], 2)

        stage.process(ink_submit("r2", "after-ink"))
        complete = [m for m in emitted if m["type"] == "complete"][-1]
        self.assertTrue(complete["success"])
        self.assertEqual(complete["result"]["text"],
                         "ECHO:after-ink__P2_INK_V2__")
        self.assertIs(stage.state_holder, holder_before)
        self.assertEqual(stage.state_holder.state_id, state_id)
        self.assertEqual(id(stage.state_holder.weights), weights_id)
        self.assertEqual(stage.reload_logic.incarnation, 2)


# ---------------------------------------------------------------------------
# 6. Real ZeroMQ + MessagePack control_reload round-trips
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_ZMQ, "pyzmq and msgpack required for socket tests")
class SocketControlReloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hr-p2-zmq-")
        self.addCleanup(self.tmp.cleanup)

    def start_stage(self, stage_cls, name, backend):
        recv_ep = free_tcp_endpoint()
        done_ep = free_tcp_endpoint()
        abort_ep = free_tcp_endpoint()
        ctx = zmq.Context()
        done = ctx.socket(zmq.PULL)
        done.LINGER = 0
        done.bind(done_ep)
        abort_pub = ctx.socket(zmq.PUB)
        abort_pub.LINGER = 0
        abort_pub.bind(abort_ep)
        push = ctx.socket(zmq.PUSH)
        push.LINGER = 0
        push.connect(recv_ep)

        if stage_cls is h3.H3ImageStage:
            stage = stage_cls(
                name, recv_ep, done_ep, abort_ep, backend,
                default_width=256, default_height=256)
        else:
            stage = stage_cls(
                name, recv_ep, done_ep, abort_ep, backend, heartbeat_s=0.2)
        box = {"thread": None}

        def cleanup():
            thread = box.get("thread")
            if thread is not None and thread.is_alive():
                try:
                    push.send(h3.pack_message({"type": "shutdown"}),
                              zmq.NOBLOCK)
                except Exception:
                    pass
                thread.join(timeout=5)
            if thread is not None and thread.is_alive():
                stage.running = False
                thread.join(timeout=5)
            for sock in (push, abort_pub, done):
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
            ctx.term()
            stage.close()

        # Registered before any fallible start/ready wait so a failure cannot
        # leak the stage thread or the ZeroMQ contexts.
        self.addCleanup(cleanup)
        stage.start()
        thread = threading.Thread(target=stage.run, daemon=True)
        thread.start()
        box["thread"] = thread
        ready = wait_frame(done, lambda m: m.get("type") == "stage_ready",
                           timeout=5.0)
        self.assertEqual(ready, {"type": "stage_ready", "from_stage": name})
        # Let the abort SUB subscription propagate before PUB frames.
        time.sleep(0.05)
        return SimpleNamespace(stage=stage, push=push, done=done,
                               abort_pub=abort_pub, backend=backend,
                               thread=thread)

    def send(self, harness, message):
        harness.push.send(h3.pack_message(message))

    def wait_ack(self, harness, tx_id, phase):
        return wait_frame(
            harness.done,
            lambda m: (m.get("type") == "control_reload_ack"
                       and m.get("tx_id") == tx_id
                       and m.get("phase") == phase),
            timeout=5.0)

    def wait_complete(self, harness):
        return wait_frame(harness.done,
                          lambda m: m.get("type") == "complete", timeout=5.0)

    def test_h3_zmq_control_reload_roundtrip_and_live_swap(self):
        backend = P2H3StubBackend()
        harness = self.start_stage(h3.H3ImageStage, "image", backend)
        stage = harness.stage
        state_id_before = stage.state_holder.state_id
        weights_id_before = id(stage.backend)

        self.send(harness, h3_submit("h3-r1", "base-prompt"))
        complete = self.wait_complete(harness)
        self.assertTrue(complete["success"], complete)
        self.assertEqual(backend.calls[-1].prompt, "base-prompt")

        hook_path = Path(self.tmp.name) / "h3_zmq_v2.py"
        hook_path.write_text(H3_HOOK_V2_SOURCE, encoding="utf-8")
        digest = sha256_file(hook_path)
        tx = "tx-h3-zmq-1"

        self.send(harness, control_msg(tx, "prepare", hook_path, digest, 2))
        prep = self.wait_ack(harness, tx, "prepare")
        self.assertTrue(prep["ok"], prep)
        self.assertEqual(prep["from_stage"], "image")
        self.assertTrue(prep["weights_preserved"])
        self.assertEqual(prep["state_id"], state_id_before)
        self.assertEqual(prep["incarnation"], 1)

        self.send(harness, control_msg(tx, "commit", target_incarnation=2))
        commit = self.wait_ack(harness, tx, "commit")
        self.assertTrue(commit["ok"], commit)
        self.assertEqual(commit["incarnation"], 2)
        self.assertTrue(commit["weights_preserved"])
        self.assertEqual(commit["state_id"], state_id_before)

        # State identity is unchanged after the wire-level swap.
        self.assertEqual(stage.reload_logic.incarnation, 2)
        self.assertEqual(id(stage.state_holder.weights), weights_id_before)
        self.assertEqual(id(stage.backend), weights_id_before)
        self.assertEqual(stage.state_holder.state_id, state_id_before)

        self.send(harness, h3_submit("h3-r2", "after-prompt"))
        complete2 = self.wait_complete(harness)
        self.assertTrue(complete2["success"], complete2)
        self.assertEqual(backend.calls[-1].prompt,
                         "after-prompt__P2_H3_V2__")
        self.assertEqual(complete2["result"]["bytes"],
                         len(complete2["result"]["data"]))

        # A bad-SHA transaction after the successful swap is rejected and
        # aborted without disturbing the active v2 logic.
        bad_tx = "tx-h3-zmq-bad"
        self.send(harness, control_msg(bad_tx, "prepare", hook_path,
                                        expected_sha256="0" * 64))
        bad_ack = self.wait_ack(harness, bad_tx, "prepare")
        self.assertFalse(bad_ack["ok"])
        self.assertIn("sha256 mismatch", bad_ack["error"])
        self.send(harness, control_msg(bad_tx, "abort"))
        abort_ack = self.wait_ack(harness, bad_tx, "abort")
        self.assertTrue(abort_ack["ok"])

        self.send(harness, h3_submit("h3-r3", "post-fault"))
        complete3 = self.wait_complete(harness)
        self.assertTrue(complete3["success"], complete3)
        self.assertEqual(backend.calls[-1].prompt,
                         "post-fault__P2_H3_V2__")

    def test_inkling_zmq_control_reload_roundtrip_and_live_swap(self):
        backend = P2InkStubBackend()
        harness = self.start_stage(ink.Inkling2Stage, "inkling2", backend)
        stage = harness.stage
        state_id_before = stage.state_holder.state_id
        weights_id_before = id(stage.backend)

        self.send(harness, ink_submit("ink-r1", "base-ink"))
        complete = self.wait_complete(harness)
        self.assertTrue(complete["success"], complete)
        self.assertEqual(complete["result"]["text"], "ECHO:base-ink")

        hook_path = Path(self.tmp.name) / "ink_zmq_v2.py"
        hook_path.write_text(INK_HOOK_V2_SOURCE, encoding="utf-8")
        digest = sha256_file(hook_path)
        tx = "tx-ink-zmq-1"

        self.send(harness, control_msg(tx, "prepare", hook_path, digest, 2))
        prep = self.wait_ack(harness, tx, "prepare")
        self.assertTrue(prep["ok"], prep)
        self.assertEqual(prep["from_stage"], "inkling2")
        self.assertTrue(prep["weights_preserved"])
        self.assertEqual(prep["state_id"], state_id_before)
        self.assertEqual(prep["incarnation"], 1)

        self.send(harness, control_msg(tx, "commit", target_incarnation=2))
        commit = self.wait_ack(harness, tx, "commit")
        self.assertTrue(commit["ok"], commit)
        self.assertEqual(commit["incarnation"], 2)
        self.assertTrue(commit["weights_preserved"])
        self.assertEqual(commit["state_id"], state_id_before)

        self.assertEqual(stage.reload_logic.incarnation, 2)
        self.assertEqual(id(stage.state_holder.weights), weights_id_before)
        self.assertEqual(id(stage.backend), weights_id_before)
        self.assertEqual(stage.state_holder.state_id, state_id_before)

        self.send(harness, ink_submit("ink-r2", "after-ink"))
        complete2 = self.wait_complete(harness)
        self.assertTrue(complete2["success"], complete2)
        self.assertEqual(complete2["result"]["text"],
                         "ECHO:after-ink__P2_INK_V2__")

    def test_abort_pub_sub_frames_are_recorded_by_pump(self):
        # The refactored _pump_abort_frames path runs inside the control
        # poll loop for both stages; an abort frame must become a tombstone.
        cases = (
            (h3.H3ImageStage, "image", P2H3StubBackend()),
            (ink.Inkling2Stage, "inkling2", P2InkStubBackend()),
        )
        for stage_cls, name, backend in cases:
            with self.subTest(stage=name):
                harness = self.start_stage(stage_cls, name, backend)
                harness.abort_pub.send(
                    h3.pack_message({"type": "abort",
                                    "request_id": "pump-probe"}))
                deadline = time.monotonic() + READY_TIMEOUT_S
                while (time.monotonic() < deadline
                       and "pump-probe" not in harness.stage.aborted):
                    time.sleep(0.02)
                self.assertIn("pump-probe", harness.stage.aborted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
