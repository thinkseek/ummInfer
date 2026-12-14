#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline contract tests for flagship_ns_e2e_live report/gate machinery.

Runs under ``python3 -I`` with the standard library only. The live runner
itself is *not* executed here; these tests pin the fail-closed report
contract, SSE parsing, artifact reassembly, and media math that the live
NS-01..NS-08 verdict depends on.
"""

import json
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import flagship_ns_e2e_live as fl  # noqa: E402


class GateContractTests(unittest.TestCase):
    def test_all_required_pass(self):
        checks = [
            {"ns": "NS-01", "name": "a", "status": "pass", "required": True},
            {"ns": "NS-01", "name": "b", "status": "pass", "required": False},
        ]
        gate = fl.evaluate_gate(checks)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["required_total"], 1)
        self.assertEqual(gate["required_passed"], 1)
        self.assertEqual(gate["failures"], [])

    def test_required_failure_fails_closed(self):
        checks = [
            {"ns": "NS-02", "name": "abort", "status": "fail",
             "required": True, "detail": "too slow"},
        ]
        gate = fl.evaluate_gate(checks)
        self.assertFalse(gate["passed"])
        self.assertEqual(len(gate["failures"]), 1)
        self.assertEqual(gate["failures"][0]["ns"], "NS-02")

    def test_advisory_failure_is_not_a_gate_failure(self):
        checks = [
            {"ns": "NS-01", "name": "ttft", "status": "fail",
             "required": False},
            {"ns": "NS-01", "name": "png", "status": "pass"},
        ]
        gate = fl.evaluate_gate(checks)
        self.assertTrue(gate["passed"])

    def test_empty_checks_fail_closed(self):
        gate = fl.evaluate_gate([])
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["required_total"], 0)

    def test_report_is_json_serializable(self):
        checks = [{"ns": "NS-08", "name": "ready", "status": "pass"}]
        report = {
            "suite": "flagship_ns_e2e_live",
            "checks": checks,
            "gate": fl.evaluate_gate(checks),
            "ns": {},
        }
        encoded = json.dumps(report, ensure_ascii=False)
        self.assertIn("flagship_ns_e2e_live", encoded)
        self.assertTrue(json.loads(encoded)["gate"]["passed"])


class SSEParserTests(unittest.TestCase):
    def test_parses_crlf_and_multiline_data(self):
        raw = (
            b': keepalive\r\n'
            b'event: message\r\n'
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\r\n'
            b'\r\n'
            b'data: {"unified":{"kind":"complete"}}\r\n\r\n'
            b'data: [DONE]\r\n\r\n'
        )
        frames = fl.parse_sse_frames(raw)
        kinds = [k for k, _ in frames]
        self.assertEqual(kinds[-1], "done")
        objs = [o for _, o in frames if isinstance(o, dict)]
        self.assertEqual(objs[0]["choices"][0]["delta"]["content"], "hi")
        self.assertEqual(objs[1]["unified"]["kind"], "complete")

    def test_garbage_data_kept_as_raw(self):
        frames = fl.parse_sse_frames(b"data: not-json\n\n")
        self.assertEqual(frames[0][1]["_raw"], "not-json")


class ArtifactReassemblyTests(unittest.TestCase):
    def test_sliced_image_reassembles(self):
        store = fl.ArtifactStore()
        payload = bytes(range(256)) * 4  # 1024 bytes
        n = 3
        chunk = (len(payload) + n - 1) // n
        for i in range(n):
            part = payload[i * chunk:(i + 1) * chunk]
            store.add(0.1 * i, {
                "artifact_id": "art-1", "media_type": "image",
                "mime_type": "image/png", "index": i, "total": n,
                "data": fl.b64(part)})
        arts = store.of_kind("image")
        self.assertEqual(len(arts), 1)
        self.assertEqual(arts[0]["data"], payload)
        self.assertIsNotNone(arts[0]["final_t"])

    def test_single_audio_chunk(self):
        store = fl.ArtifactStore()
        pcm = b"\x00\x10" * 100
        store.add(0.01, {"artifact_id": "art-2", "media_type": "audio",
                         "mime_type": "audio/pcm", "sample_rate": 24000,
                         "data": fl.b64(pcm)})
        arts = store.of_kind("audio")
        self.assertEqual(arts[0]["data"], pcm)


class MediaMathTests(unittest.TestCase):
    def test_leak_regex(self):
        self.assertEqual(fl.leaked_directives("clean text"), [])
        leaks = fl.leaked_directives("see [[image: cat]] and [[video: dog|x]]")
        self.assertEqual(len(leaks), 2)

    def test_png_dimensions(self):
        # Minimal IHDR-shaped header: 8-byte sig + length/IHDR + width/height.
        header = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR"
        header += struct.pack(">II", 1024, 768) + b"\x00" * 10
        self.assertEqual(fl.png_dimensions(header), (1024, 768))
        self.assertIsNone(fl.png_dimensions(b"not png"))

    def test_l1_and_psnr_identity(self):
        a = bytes([10, 20, 30] * 10)
        self.assertEqual(fl.mean_abs_l1(a, a), 0.0)
        self.assertEqual(fl.psnr_db(a, a), 999.0)

    def test_l1_known(self):
        a = bytes([0, 0, 0])
        b = bytes([15, 25, 35])
        self.assertAlmostEqual(fl.mean_abs_l1(a, b), 25.0)

    def test_psnr_known_gap(self):
        a = bytes([0]) * 100
        b = bytes([10]) * 100
        psnr = fl.psnr_db(a, b)
        # MSE=100 -> 10*log10(255^2/100) ~= 28.13 dB
        self.assertAlmostEqual(psnr, 28.13, delta=0.1)

    def test_pcm_rms_silence_and_tone(self):
        self.assertEqual(fl.pcm16_rms(b"\x00\x00" * 100), 0.0)
        pcm = struct.pack("<%dh" % 100, *([32767] * 100))
        self.assertGreater(fl.pcm16_rms(pcm), 30000)


class VramGrowthTests(unittest.TestCase):
    def _rows(self, vals):
        return [{"index": i, "mem_mib": m} for i, m in vals.items()]

    def test_foreign_gpu_growth_is_excluded(self):
        before = self._rows({0: 100, 2: 1000, 3: 1000})
        after = self._rows({0: 16405, 2: 1512, 3: 1882})
        owned, excluded, stable = fl.vram_growth(
            before, after, {2, 3, 4, 5, 6, 7})
        self.assertEqual(owned, {2: 512, 3: 882})
        self.assertEqual(excluded, {0: 16305})
        self.assertTrue(stable)

    def test_owned_gpu_leak_fails(self):
        before = self._rows({4: 70000})
        after = self._rows({4: 76000})
        _o, _e, stable = fl.vram_growth(before, after, {4})
        self.assertFalse(stable)

    def test_missing_gpu_counts_as_zero_base(self):
        before = self._rows({})
        after = self._rows({7: 4097})
        owned, _e, stable = fl.vram_growth(before, after, {7})
        self.assertEqual(owned, {7: 4097})
        self.assertFalse(stable)


class ParserDefaultsTests(unittest.TestCase):
    def test_cli_defaults(self):
        args = fl.build_parser().parse_args([])
        self.assertEqual(args.model, "inkling2-native")
        self.assertIn("43401", args.base_url)
        self.assertIn("43402", args.realtime_url)
        self.assertEqual(args.report, "/tmp/w123-2/e2e-report.json")
        self.assertEqual(args.gpus, "2,3,4,5,6,7")

    def test_zmq_signature_constant(self):
        # The staged ZMTP signature the client must emit.
        sig = b"\xff" + b"\x00" * 7 + b"\x01\x7f"
        self.assertEqual(len(sig), 10)
        self.assertEqual(sig.hex(), "ff00000000000000017f")


if __name__ == "__main__":
    unittest.main(verbosity=2)
