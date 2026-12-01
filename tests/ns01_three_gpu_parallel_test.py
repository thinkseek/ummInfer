#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic red/green topology, lifecycle, and scorecard fixtures."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LIVE = load_module("ns01_three_gpu_parallel_live_under_test", "tests/ns01_three_gpu_parallel_live.py")
SCORE = load_module("ns01_three_gpu_parallel_scorecard_under_test",
                    "tests/ns01_three_gpu_parallel_scorecard.py")
NS03 = load_module("ns03_routing_three_gpu_under_test", "tests/ns03_routing_live.py")


class TopologyTest(unittest.TestCase):
    def setUp(self):
        self.prereg = json.loads((ROOT / "benchmarks/ns01-three-gpu-parallel/preregistration.json").read_text())

    def test_frozen_disjoint_mapping_and_no_public_device_control(self):
        parallel = self.prereg["topologies"]["parallel"]["mapping"]
        self.assertEqual(parallel, {"entry_asr": 0, "tts": 0, "vlm": 1, "image": 7, "video": 7})
        self.assertEqual({parallel["entry_asr"], parallel["tts"]}, {0})
        self.assertEqual(parallel["vlm"], 1)
        self.assertEqual({parallel["image"], parallel["video"]}, {7})
        self.assertTrue(set(parallel.values()).isdisjoint({2, 3, 4, 5, 6}))
        source = (ROOT / "src/main.cpp").read_text()
        self.assertNotIn("three-gpu", source)
        self.assertNotIn("device-topology", source)

    def test_ns03_opt_in_mapping_preserves_default_and_residency(self):
        stack = NS03.Stack.__new__(NS03.Stack)
        stack.args = type("Args", (), {"gpu": 7, "three_gpu_residency": False})()
        self.assertEqual([stack.gpu_for(stage) for stage in ("vlm", "image", "tts", "video")],
                         [7, 7, 7, 7])
        stack.args.three_gpu_residency = True
        self.assertEqual([stack.gpu_for(stage) for stage in ("vlm", "image", "tts", "video")],
                         [1, 7, 0, 7])
        stack.wan_used = True
        stack.restore_after_wan()  # no stop/reload in resident mode
        self.assertTrue(stack.wan_used)

    def test_owned_process_start_tick_uses_child_pid(self):
        stack = LIVE.Stack.__new__(LIVE.Stack)
        stack.topology = "serial"
        stack.out = Path("/unused")
        stack.env = {}
        stack.processes, stack.stage_events = [], []
        child = type("Child", (), {"pid": 12345})()
        managed = type("Managed", (), {"name": "server", "process": child, "start_ns": 999})()
        with mock.patch.object(LIVE.base, "ManagedProcess", return_value=managed) as factory:
            result = stack.process("server", ["binary"], "server.log")
            stack.process("server", ["binary"], "server.log")
        self.assertIs(result, managed)
        self.assertEqual(stack.stage_events[0], {"event": "process_start", "stage": "server",
                                                 "physical_gpu": 7, "monotonic_ns": 999, "pid": 12345})
        self.assertEqual(len(stack.stage_events), 2)
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(factory.call_args_list[0].args[2].name, "server.log")
        self.assertEqual(factory.call_args_list[1].args[2].name, "server-2.log")

    def test_parallel_launches_every_model_before_readiness_and_never_switches(self):
        stack = LIVE.Stack.__new__(LIVE.Stack)
        stack.topology = "parallel"
        stack.out = Path("/unused")
        stack.args = type("Args", (), {"timeout": 1})()
        stack.devices = []
        stack.monitors = {}
        stack.taps = {}
        stack.ep = {name: name for name in ("vlm-tap-in", "vlm-in", "image-tap-in", "image-in",
                                             "tts-tap-in", "tts-in", "tts-output-in", "completion",
                                             "video-tap-in", "video-in")}
        calls = []
        for name in ("start_server", "start_entry", "start_vlm"):
            setattr(stack, name, lambda name=name: calls.append(name))
        for name in ("start_tts", "start_wan", "start_flux"):
            setattr(stack, name, lambda wait=True, name=name: calls.append((name, wait)))
        stack.wait_ready = lambda proc, needle: calls.append(("ready", proc))
        stack.server = type("Server", (), {"process": type("Process", (), {"poll": lambda self: None})()})()
        stack.entry, stack.vlm, stack.tts, stack.wan, stack.flux = "asr", "vlm", "tts", "wan", "image"
        stack.port = 45678
        with mock.patch.object(LIVE.base, "GpuMonitor", lambda *args: object()), \
             mock.patch.object(LIVE.base, "TapProxy", lambda *args: object()), \
             mock.patch.object(LIVE.opening, "http_json", return_value=(200, {})):
            stack.start()
        launch_positions = [calls.index(("start_tts", False)), calls.index(("start_wan", False)),
                            calls.index(("start_flux", False))]
        first_ready = next(index for index, call in enumerate(calls)
                           if isinstance(call, tuple) and call[0] == "ready")
        self.assertTrue(all(position < first_ready for position in launch_positions))
        self.assertNotIn("stage_switch", calls)

    def serial_stack(self, video=False, fail=False):
        stack = LIVE.Stack.__new__(LIVE.Stack)
        stack.args = type("Args", (), {"timeout": 1})()
        stack.topology = "serial"
        stack.out = Path("/unused")
        stack.ep = {"image-in": "image", "tts-in": "tts", "video-in": "video"}
        stack.body = {"session_id": "fixture"}
        stack.port = 45679
        stack.flux = object()
        stack.tts = None
        stack.wan = None
        stack.calls = []
        stack.stop_process = lambda proc, endpoint: stack.calls.append(("stop", endpoint))
        stack.start_tts = lambda: (stack.calls.append("start_tts"), setattr(stack, "tts",
            type("TTS", (), {"process": type("Process", (), {"poll": lambda self: None})()})()))
        stack.start_wan = lambda: stack.calls.append("start_wan")
        original_switch = stack.switch
        stack.switch = lambda name, source, target, action: (
            stack.calls.append(("switch", name)), original_switch(name, source, target, action))
        stack.stage_events = []
        stack.gpu_for = lambda name: 7
        return stack

    def test_serial_switch_and_video_dependency(self):
        for video in (False, True):
            stack = self.serial_stack(video)
            source, seen, done = threading.Event(), threading.Event(), threading.Event()
            source.set()
            if video:
                seen.set()
            errors, switches = [], []
            state = {"submitted": 1, "completed": 1, "failed": 0, "aborted": 0}
            with mock.patch.object(LIVE.base, "trace_records", return_value=[{
                       "event": "legs_snapshot", "phase": "outputs_started", "request_id": "http-1"}]), \
                 mock.patch.object(LIVE.base, "coordinator_stage_state", return_value=state), \
                 mock.patch.object(LIVE.base, "clock_ns", side_effect=range(1, 100)):
                stack.serial_manager(["http-1"], source, seen, done, switches, errors)
            self.assertEqual(errors, [])
            self.assertEqual(switches, ["flux_to_tts"] + (["tts_to_wan"] if video else []))
            self.assertEqual(stack.calls.count("start_wan"), 1 if video else 0)

    def test_trace_rotation_does_not_forget_outputs_started(self):
        stack = self.serial_stack()
        source, seen, done = threading.Event(), threading.Event(), threading.Event()
        source.set()
        errors, switches = [], []
        traces = [[{"event": "legs_snapshot", "phase": "outputs_started", "request_id": "http-1"}], []]
        states = [{"submitted": 1, "completed": 0, "failed": 0, "aborted": 0},
                  {"submitted": 1, "completed": 1, "failed": 0, "aborted": 0}]
        with mock.patch.object(LIVE.base, "trace_records", side_effect=traces), \
             mock.patch.object(LIVE.base, "coordinator_stage_state", side_effect=states), \
             mock.patch.object(LIVE.base, "clock_ns", side_effect=range(1, 100)):
            stack.serial_manager(["http-1"], source, seen, done, switches, errors)
        self.assertEqual(errors, [])
        self.assertEqual(switches, ["flux_to_tts"])

    def test_warm_drain_requires_new_tts_children_not_cold_counters(self):
        stack = self.serial_stack()
        source, seen, done = threading.Event(), threading.Event(), threading.Event()
        source.set()
        errors, switches = [], []
        trace = [{"event": "legs_snapshot", "phase": "outputs_started", "request_id": "http-2"}]
        states = [{"submitted": 97, "completed": 97, "failed": 0, "aborted": 0},
                  {"submitted": 98, "completed": 98, "failed": 0, "aborted": 0}]
        with mock.patch.object(LIVE.base, "trace_records", return_value=trace), \
             mock.patch.object(LIVE.base, "coordinator_stage_state", side_effect=states) as state, \
             mock.patch.object(LIVE.base, "clock_ns", side_effect=range(1, 100)):
            stack.serial_manager(["http-2"], source, seen, done, switches, errors,
                                 {"submitted": 97, "settled": 97})
        self.assertEqual(errors, [])
        self.assertEqual(state.call_count, 2)

    def test_manager_failure_aborts_same_request_and_releases_waiter(self):
        stack = self.serial_stack()
        source, seen, done = threading.Event(), threading.Event(), threading.Event()
        source.set()
        errors, switches, aborts = [], [], []
        with mock.patch.object(LIVE.base, "trace_records", side_effect=RuntimeError("trace failed")), \
             mock.patch.object(LIVE.opening, "http_json", side_effect=lambda *args, **kwargs:
                               aborts.append((args, kwargs)) or (200, {"success": True})):
            stack.serial_manager(["http-1"], source, seen, done, switches, errors)
        self.assertTrue(source.is_set())
        self.assertEqual(errors, ["trace failed"])
        self.assertEqual(aborts[0][0][1:4], ("POST", "/abort", {
            "request_id": "http-1", "session_id": "fixture"}))


class ScorecardTest(unittest.TestCase):
    def legacy_arm(self):
        return {
            "case": "chinese", "repetition": 1, "arm": "before", "terminal_state": "completed",
            "failures": ["I2V_MEDIA_MISSING"], "health_final": {"in_flight": 0},
            "content": {"tag_leaks": 0}, "pcm": {"public_sha256": "pcm", "native_tts_tag_leaks": 0,
                                               "unowned_public_chunks": 0},
            "tts_legs": [{"request_id": "http-1:tts:0", "ordinal": 0, "pcm_sha256": "leg",
                          "natural_eos": True, "native_chunk_order_exact": True,
                          "public_pcm_exact": True, "native_terminal_success": True,
                          "terminal_wav_exact": True, "producer_join_exact": True,
                          "native_terminal_count": 1}],
        }

    def raw_arm(self):
        return {"clean_text_sha256": "text", "visual_slots": [], "source": {"sha256": "image"},
                "video": None, "health_final": {"in_flight": 0}}

    def test_exact_pair_allows_same_preexisting_missing_i2v(self):
        before, after = self.legacy_arm(), self.legacy_arm()
        after["arm"] = "after"
        result = SCORE.exact_integrity(self.raw_arm(), self.raw_arm(), before, after)
        self.assertTrue(result["pass"])
        self.assertEqual(result["nondeterministic_or_topology_differences"], [])

    def test_sequence_only_slot_shift_is_reported_not_content_nondeterminism(self):
        before, after = self.legacy_arm(), self.legacy_arm()
        after["arm"] = "after"
        raw_before = self.raw_arm()
        raw_before["visual_slots"] = [{"slot_id": "slot-0", "slot_index": 0, "media_type": "image",
                                       "stage": "image", "prompt": "same", "seq": 10, "server_seq": 10}]
        raw_after = self.raw_arm()
        raw_after["visual_slots"] = [dict(raw_before["visual_slots"][0], seq=20, server_seq=20)]
        result = SCORE.exact_integrity(raw_before, raw_after, before, after)
        self.assertTrue(result["pass"])
        self.assertEqual(result["expected_ordering_differences"][0]["before_seq"], 10)
        self.assertEqual(result["expected_ordering_differences"][0]["after_seq"], 20)
        raw_after["visual_slots"][0]["prompt"] = "different"
        self.assertFalse(SCORE.exact_integrity(raw_before, raw_after, before, after)["pass"])

    def test_nondeterministic_pcm_or_text_is_explicit_and_rejected(self):
        before, after = self.legacy_arm(), self.legacy_arm()
        after["arm"] = "after"
        after["pcm"]["public_sha256"] = "different"
        raw_after = self.raw_arm()
        raw_after["clean_text_sha256"] = "different-text"
        result = SCORE.exact_integrity(self.raw_arm(), raw_after, before, after)
        self.assertFalse(result["pass"])
        self.assertEqual(result["nondeterministic_or_topology_differences"],
                         ["clean_text_sha256", "public_pcm_sha256"])

    def test_after_only_lifecycle_failure_rejected(self):
        before, after = self.legacy_arm(), self.legacy_arm()
        after["arm"] = "after"
        after["failures"].append("TTS_NATURAL_EOS:http-1:tts:1")
        result = SCORE.exact_integrity(self.raw_arm(), self.raw_arm(), before, after)
        self.assertFalse(result["pass"])
        self.assertIn("AFTER_ONLY:TTS_NATURAL_EOS:http-1:tts:1", result["failures"])

    def test_overlap_is_bounded_and_missing_media_is_zero_not_fabricated(self):
        self.assertEqual(SCORE.overlap([1.0, 5.0], [3.0, 8.0]), 2.0)
        self.assertEqual(SCORE.overlap([1.0, 2.0], [3.0, 8.0]), 0.0)
        self.assertEqual(SCORE.overlap(None, [3.0, 8.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
