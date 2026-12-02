#!/usr/bin/env python3
"""W3 cross-layer schema consistency contract: C++ <-> Web UI <-> macOS ummmlx.

This test is the automated lock for the W3 type/schema alignment task. It does
not need a server, a model, a GPU, or a built binary:

  1. tests/fixtures/w3_cross_layer_wire.json is the shared canonical wire
     document: one canonical ``unified`` SSE envelope per event kind (with
     engine-realistic ``is_final`` flags), one frame-selection rule matrix
     shared with the Swift test target, and one minimal Web session export.
  2. The C++ producer surface (``unified_event_json`` in
     src/serve/openai_helpers.cpp) must emit every envelope key the contract
     registry lists. Since W7 the four C++ frame_selection gates (HTTP helper,
     engine schema validator, native Qwen38 stage parser, typed client) share
     one source of truth in
     include/umminfer/proto/frame_selection.hpp: policy vocabulary, the
     4/8/16 budget triple, the [0,1] threshold bounds and the exact error
     strings. This test pins that consolidation and the canonical wording.
  3. The Swift decoder surface (``root["..."]``/``raw["..."]`` reads in
     UnifiedStream.swift plus CodingKey raw values) must cover every
     envelope/artifact wire key; the Web page must reference every shared
     key. Two event-level metadata keys are intentionally not consumed by the
     Web client (``is_final``: terminal state is driven by ``kind``;
     ``text_offset``: slot order is driven by gap-free ``seq``); both are
     decoded by Swift and emitted by C++.
  4. When node is available, ONE node subprocess executes the real Web
     frame serializer over the shared matrix and the real Web continuity
     badge projector over the golden slot/leg-error events. Set
     REQUIRE_NODE=1 to turn the node absence skip into a failure (CI).
  5. The Web and Swift session-export key sets must match, and the schema
     markers must name each other's format.

The same fixture is consumed by
clients/ummmlx/Tests/ummmlxTests/CrossLayerSchemaContractTests.swift
(``swift test``) and the C++ emitter is pinned by
tests/unified_contract_test.cpp::test_w3_cross_layer_unified_wire_surface
(``zig build test``). This file is auto-discovered by
tools/run_offline_python_tests.py (``tests/*_test.py``).

Usage: python3 -I tests/cross_layer_schema_contract_test.py
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "w3_cross_layer_wire.json"

CPP_WIRE = REPO_ROOT / "src" / "serve" / "openai_helpers.cpp"
CPP_SCHEMA = REPO_ROOT / "src" / "pipeline" / "unified_schema.cpp"
CPP_NATIVE_FRAME = REPO_ROOT / "native" / "stage_cli" / "stage_common.cpp"
CPP_FRAME_SSOT = REPO_ROOT / "include" / "umminfer" / "proto" / "frame_selection.hpp"
CPP_CLIENT = REPO_ROOT / "src" / "client" / "openai.cpp"
WEB_PAGE = REPO_ROOT / "web" / "index.html"
SWIFT_STREAM = REPO_ROOT / "clients" / "ummmlx" / "Sources" / "ummmlx" / "UnifiedStream.swift"
SWIFT_EXPORT = REPO_ROOT / "clients" / "ummmlx" / "Sources" / "ummmlx" / "SessionExport.swift"
SWIFT_CLIENT = REPO_ROOT / "clients" / "ummmlx" / "Sources" / "ummmlx" / "ChatClient.swift"

WEB_SCHEMA = "umminfer-web-session-export-v1"
SWIFT_SCHEMA = "umminfer-session-export-v1"

# Keys of the inner "unified" SSE envelope (docs/mixed-output-contract.md,
# serialized by unified_event_json). Every key is produced by C++ and decoded
# by Swift. The Web client consumes the subset it renders; WEB_UNUSED_METADATA
# lists the two it intentionally does not read.
ENVELOPE_KEYS = [
    "kind", "stage", "seq", "session_id", "is_final", "text", "error",
    "request_id", "artifact", "slot_id", "slot_index", "media_type", "prompt",
    "text_offset", "continuity_mode", "anchor_slot_index", "anchor_explicit",
    "anchor_sha256", "telemetry", "legs",
]
WEB_UNUSED_METADATA = {"is_final", "text_offset"}

ARTIFACT_KEYS = [
    "artifact_id", "media_type", "mime_type", "encoding", "data", "index",
    "total", "bytes", "sha256", "format", "sample_rate", "channels",
    "stream_index", "slot_id", "slot_index", "anchor_slot_index",
    "anchor_explicit", "anchor_sha256",
]
# Descriptor display metadata: produced by C++ stages and carried in the wire
# descriptor/fixture, but not modeled as typed fields by the Swift artifact
# value objects or consumed by the Web renderer (clients render decoded bytes
# and use mime_type). Classified producer-only rather than forced into every
# client model.
PRODUCER_ONLY_ARTIFACT_KEYS = ["size", "seed", "fps", "seconds"]

FRAME_KEYS = [
    "frame_selection", "policy", "motion_threshold", "scene_threshold",
    "max_frames",
]

SESSION_ROOT_KEYS = [
    "schema", "exported_at", "session_id", "model", "turn_count", "turns",
    "video_frame_selection",
]
SESSION_SLOT_KEYS = [
    "slot_id", "slot_index", "kind", "prompt", "bytes", "sha256",
    "continuity_mode", "anchor_slot_index", "anchor_explicit",
    "anchor_sha256", "error",
]

# Engine-realistic is_final per fixture case (src/pipeline/unified.cpp):
# streaming deltas/partials and visual_slot/leg_error events leave the struct
# default false; ASR final, artifact chunks and terminal events set true.
EXPECTED_IS_FINAL = {
    "vlm_delta": False,
    "asr_partial": False,
    "asr_final": True,
    "visual_slot_slot0_image": False,
    "visual_slot_slot1_explicit_i2v": False,
    "artifact_image_slot0_final": True,
    "artifact_video_slot1_anchored_final": True,
    "artifact_audio_pcm_stream_chunk": True,
    "leg_error_slot2_explicit_anchor": False,
    "complete_with_legs": True,
    "error_terminal": True,
    "cancelled_terminal_empty_stage": True,
}

FRAME_SSOT_INCLUDE = '#include "umminfer/proto/frame_selection.hpp"'


def load_fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def read(path):
    return path.read_text(encoding="utf-8")


def cpp_unified_event_json_keys():
    """Return the literal wire keys emitted by unified_event_json.

    The six base keys ride the nlohmann initializer list
    (``json out = {{"kind", ...}, ...}``); conditional keys use
    ``out["key"] = ...``. Collect both shapes.
    """
    text = read(CPP_WIRE)
    start = text.index("json unified_event_json(const UnifiedEvent& event) {")
    end = text.index("\n}\n", start)
    body = text[start:end]
    keys = set(re.findall(r'out\["([A-Za-z0-9_]+)"\]', body))
    keys.update(re.findall(r'\{"([A-Za-z0-9_]+)"\s*,', body))
    return keys, body


def swift_surface_keys():
    """Keys the Swift client actually reads/encodes on the wire.

    Manual JSON parsing uses ``root["k"]``/``raw["k"]``/``object["k"]``/
    ``obj["k"]`` subscripts; Codable models declare ``case x = "snake_key"``
    CodingKeys. Whole-file substring presence would miss a decoder that stops
    reading a key, so extract the real surface.
    """
    texts = [read(SWIFT_STREAM), read(SWIFT_EXPORT), read(SWIFT_CLIENT)]
    keys = set()
    for text in texts:
        keys.update(re.findall(
            r'(?:root|raw|object|obj|entry)\["([a-z0-9_]+)"\]', text))
        # decodeArtifact's local require("artifact_id") closure indexes raw.
        keys.update(re.findall(r'require\(\s*"([a-z0-9_]+)"', text))
        keys.update(re.findall(r'=\s*"([a-z0-9_]+)"', text))
    return keys


def swift_coding_key_present(block, wire_key):
    """A Swift CodingKey either has an explicit snake_case raw value or a
    bare case whose name equals the single-word wire key (e.g. `case schema`)."""
    if f'= "{wire_key}"' in block:
        return True
    return re.search(rf'\bcase\s+{re.escape(wire_key)}\b', block) is not None


class CrossLayerSchemaContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture()
        cls.web = read(WEB_PAGE)
        cls.swift_bundle = "\n".join(read(p) for p in
                                    (SWIFT_STREAM, SWIFT_EXPORT, SWIFT_CLIENT))
        cls.swift_surface = swift_surface_keys()
        cls.cpp_wire = read(CPP_WIRE)
        cls.cpp_schema = read(CPP_SCHEMA)
        cls.cpp_native = read(CPP_NATIVE_FRAME)
        cls.cpp_frame_ssot = read(CPP_FRAME_SSOT)
        cls.cpp_client = read(CPP_CLIENT)

    def test_fixture_document_is_complete_and_is_final_realistic(self):
        events = self.fixture["unified_events"]
        self.assertGreaterEqual(len(events), 12)
        seen_kinds = set()
        for case in events:
            name = case["case"]
            event = case["event"]
            for required in ("kind", "stage", "seq", "session_id", "text",
                             "is_final"):
                self.assertIn(required, event, f"{name} missing {required}")
            self.assertEqual(event["kind"], case["expect_kind"], name)
            self.assertEqual(event["is_final"], EXPECTED_IS_FINAL[name],
                             f"{name} is_final must match engine semantics")
            seen_kinds.add(event["kind"])
            if event["kind"] == "visual_slot":
                self.assertTrue(event["slot_id"])
                self.assertIsInstance(event["slot_index"], int)
                self.assertIn(event["media_type"], ("image", "video"))
            if event["kind"] == "artifact":
                artifact = event["artifact"]
                for required in ("artifact_id", "media_type", "mime_type",
                                 "encoding", "index", "total", "data"):
                    self.assertIn(required, artifact,
                                  f"{name} artifact missing {required}")
                self.assertEqual(artifact["encoding"], "base64")
        for kind in ("asr_partial", "asr_final", "vlm_delta", "visual_slot",
                     "artifact", "leg_error", "complete", "error", "cancelled"):
            self.assertIn(kind, seen_kinds, f"fixture lacks event kind {kind}")
        self.assertGreaterEqual(len(self.fixture["frame_matrix"]), 15)
        self.assertEqual(self.fixture["session_web"]["schema"], WEB_SCHEMA)

    def test_cpp_producer_emits_every_envelope_key(self):
        keys, body = cpp_unified_event_json_keys()
        missing = [k for k in ENVELOPE_KEYS if k not in keys]
        self.assertEqual(missing, [],
                         f"unified_event_json no longer emits envelope keys: {missing}; "
                         f"emitted={sorted(keys)}")
        # The anchor digest is deliberately absent on visual_slot but present
        # on leg_error/artifact/legs; the serializer must keep that conditional.
        self.assertIn('event.kind == UnifiedEvent::Kind::kVisualSlot', body)

    def test_cpp_frame_validators_share_one_source_of_truth(self):
        # W7 consolidation: the frame_selection wire contract lives once in
        # include/umminfer/proto/frame_selection.hpp. The two Value gates
        # call the canonical validator; the nlohmann HTTP gate and the typed
        # client gate keep their transport traversal but derive every rule and
        # message from the shared predicates/constants. No site may keep a
        # private copy of the frozen budget guard.
        header = self.cpp_frame_ssot
        self.assertIn("struct FrameSelectionSpec", header)
        self.assertIn("validate_and_parse_frame_selection(const Value& selection",
                      header)
        self.assertIn("is_valid_frame_selection_budget(int64_t value)", header)
        self.assertIn("is_valid_frame_selection_threshold(double value)", header)
        # Frozen rule bodies.
        self.assertIn("return value == 4 || value == 8 || value == 16;", header)
        self.assertIn("std::isfinite(value) && value >= 0.0 && value <= 1.0",
                      header)
        self.assertIn('policy == "uniform" || policy == "temporal"', header)
        # Canonical error wording, byte-frozen against the W3 contract.
        for message in (
            "video_url.frame_selection must be an object",
            "video_url.frame_selection.policy must be uniform or temporal",
            "video_url.frame_selection.max_frames must be an integer",
            "video_url.frame_selection.max_frames must be exactly 4, 8, or 16",
            "uniform video frame_selection does not accept temporal thresholds",
            "unsupported video_url.frame_selection field: ",
            "video_url.frame_selection.",
            " must be a number",
            " must be in [0,1]",
        ):
            self.assertIn(message, header,
                          f"SSOT header missing canonical wording: {message}")

        # The two umminfer::Value gates call the canonical validator directly.
        for name, text in (("unified_schema", self.cpp_schema),
                           ("stage_common", self.cpp_native)):
            self.assertIn(FRAME_SSOT_INCLUDE, text,
                          f"{name} must include the frame_selection SSOT header")
            self.assertIn("validate_and_parse_frame_selection(", text,
                          f"{name} must call the canonical Value validator")
            self.assertNotIn("parsed != 4 && parsed != 8 && parsed != 16", text,
                             f"{name} still duplicates the 4/8/16 budget guard")
        # The HTTP boundary keeps its nlohmann traversal but uses shared rules.
        self.assertIn(FRAME_SSOT_INCLUDE, self.cpp_wire)
        self.assertIn("frame_selection::is_valid_policy", self.cpp_wire)
        self.assertIn("frame_selection::is_valid_frame_selection_budget",
                      self.cpp_wire)
        self.assertIn("frame_selection::is_valid_frame_selection_threshold",
                      self.cpp_wire)
        self.assertIn("frame_selection::kObjectError", self.cpp_wire)
        self.assertNotIn("parsed != 4 && parsed != 8 && parsed != 16",
                         self.cpp_wire)
        # The typed client gate shares the predicates and canonical messages.
        self.assertIn(FRAME_SSOT_INCLUDE, self.cpp_client)
        self.assertIn("frame_selection::is_valid_policy", self.cpp_client)
        self.assertIn("frame_selection::is_valid_frame_selection_budget",
                      self.cpp_client)
        self.assertIn("frame_selection::is_valid_frame_selection_threshold",
                      self.cpp_client)

    def test_narrative_continuity_wire_validation_lives_in_schema(self):
        # W7: continuity_mode/style_anchor type rules moved from the engine
        # submit copy into validate_submission (unified_schema). The exact
        # messages and the 256-byte anchor bound must be pinned here.
        schema = self.cpp_schema
        header_hpp = read(CPP_SCHEMA.with_suffix(".hpp"))
        self.assertIn('std::string narrative_continuity_mode = "off";', header_hpp)
        self.assertIn("std::string narrative_style_anchor;", header_hpp)
        self.assertIn(
            "narrative.continuity_mode must be 'off', 'prompt_anchor', or 'i2v_chain'",
            schema)
        self.assertIn("narrative.style_anchor must be a string", schema)
        self.assertIn("narrative.style_anchor must be at most 256 UTF-8 bytes",
                      schema)
        self.assertIn('out.narrative_continuity_mode = "prompt_anchor";', schema)

    def test_web_and_swift_reference_every_shared_wire_key(self):
        shared_keys = sorted(set(
            ENVELOPE_KEYS + ARTIFACT_KEYS + FRAME_KEYS + SESSION_ROOT_KEYS
            + SESSION_SLOT_KEYS))
        web_missing = [k for k in shared_keys
                       if k not in WEB_UNUSED_METADATA and k not in self.web]
        swift_missing = [k for k in shared_keys if k not in self.swift_bundle]
        self.assertEqual(web_missing, [],
                         f"web/index.html no longer references wire keys: {web_missing}")
        self.assertEqual(swift_missing, [],
                         f"ummmlx Swift sources no longer reference wire keys: {swift_missing}")

    def test_swift_decoder_surface_covers_envelope_and_artifact_keys(self):
        # Stronger than substring presence: every typed envelope/artifact key
        # must be read by the real Swift decoder/CodingKeys surface. Request
        # keys (frame_selection parent) are covered by the whole-source parity
        # test and the shared frame matrix instead.
        required = set(ENVELOPE_KEYS) | set(ARTIFACT_KEYS)
        missing = sorted(k for k in required if k not in self.swift_surface)
        self.assertEqual(missing, [],
                         "Swift UnifiedDecode/CodingKeys surface lost keys: "
                         f"{missing}; surface={sorted(self.swift_surface)}")

    def test_session_export_key_sets_match_between_web_and_swift(self):
        web = self.web
        # Web root writer in buildSessionExportJson.
        for key in SESSION_ROOT_KEYS:
            self.assertRegex(web, rf"\b{re.escape(key)}\s*:",
                             f"web session export writer missing root key {key}")
        # Swift SessionExportReport CodingKeys carry the same root keys.
        export_text = read(SWIFT_EXPORT)
        report_block = export_text.split("struct SessionExportReport", 1)[1]
        report_block = report_block.split("enum CodingKeys", 1)[1].split("}", 1)[0]
        for key in SESSION_ROOT_KEYS:
            self.assertTrue(swift_coding_key_present(report_block, key),
                            f"Swift SessionExportReport CodingKeys missing {key}")
        # Visual slot key set: Swift SessionExportVisualSlot CodingKeys vs the
        # web slot writer/parser vocabulary.
        slot_block = export_text.split("struct SessionExportVisualSlot", 1)[1]
        slot_block = slot_block.split("enum CodingKeys", 1)[1].split("}", 1)[0]
        for key in SESSION_SLOT_KEYS:
            self.assertTrue(swift_coding_key_present(slot_block, key),
                            f"Swift visual slot CodingKeys missing {key}")
            self.assertIn(key, web, f"web session slot vocabulary missing {key}")

    def test_session_schema_markers_cross_name_each_other(self):
        swift_export_text = read(SWIFT_EXPORT)
        self.assertIn(f"const SESSION_EXPORT_SCHEMA = '{WEB_SCHEMA}'", self.web)
        self.assertIn(f'static let schema = "{SWIFT_SCHEMA}"', swift_export_text)
        self.assertIn(f'static let webSchema = "{WEB_SCHEMA}"', swift_export_text)
        # The Web importer accepts the Swift-native schema as well.
        self.assertIn(SWIFT_SCHEMA, self.web)
        # The shared fixture is a Web schema document the Swift importer reads.
        self.assertEqual(self.fixture["session_web"]["schema"], WEB_SCHEMA)

    def test_narrative_max_slots_range_matches_all_layers(self):
        # Frozen contract: narrative.max_slots integer in [1, 6]
        # (docs/mixed-output-contract.md). The Web number input, the C++
        # validator and the Swift clamp must all expose the same ceiling.
        self.assertRegex(
            self.web,
            r'<input id="maxSlots" type="number" min="1" max="6"[^>]*>',
            "web maxSlots control must allow the contract ceiling 6")
        self.assertIn("slots->as_int() < 1 || slots->as_int() > 6",
                      self.cpp_schema,
                      "C++ narrative.max_slots validator must bound [1,6]")
        chat_model = read(REPO_ROOT / "clients" / "ummmlx" / "Sources" /
                          "ummmlx" / "ChatModel.swift")
        self.assertIn("min(max(narrativeMaxSlots, 1), 6)", chat_model,
                      "Swift narrative max slots clamp must ceiling at 6")
        # The Web serializer clamps typed values into the same range.
        self.assertIn("Math.min(6, Math.max(1, slotsVal))", self.web)

    def test_producer_only_descriptor_metadata_is_pinned_on_cpp_side(self):
        # size/seed/fps/seconds are stage descriptor metadata emitted by C++
        # and present in the golden artifacts; clients render bytes and do not
        # model these fields. Pin the producer side and fixture classification.
        for key in PRODUCER_ONLY_ARTIFACT_KEYS:
            self.assertIn(
                key,
                self.cpp_wire + self.cpp_schema
                + read(REPO_ROOT / "src" / "pipeline" / "unified.cpp"),
                f"C++ producer must emit descriptor metadata {key}")
        artifact_blob = json.dumps(self.fixture["unified_events"])
        for key in ("size", "seed", "fps", "seconds"):
            self.assertIn(key, artifact_blob, f"golden fixture should carry {key}")

    def test_w3_followup_p1_contract_fixes_are_pinned(self):
        # Follow-up audit fixes (second W3 commit):
        # 1) HTTP validator enforces the frozen contract generation bounds
        #    (docs/mixed-output-contract.md: num_frames [1,241],
        #    guidance_scale [0,30]) and signed-64 seed range for nested
        #    image/video options.
        self.assertIn(
            'video["num_frames"].get<int64_t>() > 241', self.cpp_wire)
        self.assertIn(
            "video.num_frames must be an integer between 1 and 241",
            self.cpp_wire)
        self.assertIn(
            'video["guidance_scale"].get<double>() > 30.0', self.cpp_wire)
        self.assertIn(
            "video.guidance_scale must be a finite number between 0 and 30",
            self.cpp_wire)
        self.assertEqual(
            self.cpp_wire.count("seed must be a signed 64-bit integer"), 2,
            "image.seed and video.seed both need the int64 overflow guard")
        # 2) The artifact chunk chokepoint strips protocol-owned/internal
        #    keys from every chunk descriptor (CPPW-04/STAGE-01).
        self.assertIn(
            'key == "data" || key == "bytes" || key == "sha256" ||\n'
            '        key == obs::kRequestTelemetryResultKey',
            self.cpp_schema)
        # 3) Terminal legs projection never emits pending/running for an
        #    unstarted TTS aggregate after a primary failure/cancel (CPPW-01).
        unified_cpp = read(REPO_ROOT / "src" / "pipeline" / "unified.cpp")
        self.assertRegex(
            unified_cpp,
            r'record\.tts_legs\.empty\(\)\s*&&\s*'
            r'record\.public_info\.state != "completed"')
        self.assertIn("bool any_unresolved = false;", unified_cpp)
        # 4) The C++ regression tests are registered in the runner.
        cpp_test = read(REPO_ROOT / "tests" / "unified_contract_test.cpp")
        self.assertIn("RUN(test_w3_artifact_slice_strips_internal_keys());",
                      cpp_test)
        self.assertIn(
            "RUN(test_w3_primary_failure_terminal_legs_are_terminal());",
            cpp_test)
        self.assertIn("video.num_frames=242 must return 400", cpp_test)
        self.assertIn("video.guidance_scale=31 must return 400", cpp_test)
        # 5) Swift exempts streamed audio/pcm sentences from the 60 MiB
        #    terminal-artifact aggregate (SWIFT-01), with a regression test.
        self.assertIn('chunk.mimeType != "audio/pcm"', self.swift_bundle)
        swift_tests = read(REPO_ROOT / "clients" / "ummmlx" / "Tests" /
                           "ummmlxTests" / "UnifiedStreamTests.swift")
        self.assertIn("testStreamedPCMSentencesExemptFromAggregateLimit",
                      swift_tests)

    def test_shared_matrix_and_web_projectors_in_node(self):
        node = shutil.which("node")
        if not node:
            if os.environ.get("REQUIRE_NODE") == "1":
                self.fail("REQUIRE_NODE=1 but node was not found on PATH")
            self.skipTest("node not installed; web JS harnesses run in web_ui_contract_test")
        script = self.web
        frame_block = script.split("// VIDEO_FRAME_SELECTION_BEGIN", 1)[1].split(
            "// VIDEO_FRAME_SELECTION_END", 1)[0]
        narrative_block = script.split("// NARRATIVE_CONTINUITY_BEGIN", 1)[1].split(
            "// NARRATIVE_CONTINUITY_END", 1)[0]
        fixture_json = json.dumps(self.fixture, ensure_ascii=False)
        harness = frame_block + "\n" + narrative_block + """
const FIXTURE = __FIXTURE__;
let failures = 0;
function check(cond, msg) {
  if (!cond) { console.error("ASSERT FAIL:", msg); failures += 1; }
}

// 1) Shared frame-selection matrix through the real Web serializer.
for (const c of FIXTURE.frame_matrix) {
  let thrown = null;
  let sel;
  try {
    sel = parseVideoFrameSelection(c.policy, c.motion_text, c.scene_text, c.budget_text);
  } catch (e) { thrown = e; }
  if (c.ok) {
    check(!thrown, c.name + " unexpected throw: " + (thrown && thrown.message));
    if (!thrown) {
      const part = videoURLPart("data:video/mp4;base64,AAAA", sel);
      const got = part.video_url.frame_selection || null;
      check(JSON.stringify(got) === JSON.stringify(c.wire),
            c.name + " wire mismatch: " + JSON.stringify(got) + " != " + JSON.stringify(c.wire));
    }
  } else {
    check(thrown !== null, c.name + " expected rejection but serializer accepted");
  }
}

// 2) Golden continuity events through the real Web badge projector.
const byCase = Object.fromEntries(
  FIXTURE.unified_events.map((e) => [e.case, e.event]));
const slot0 = visualSlotContinuityBadge(byCase["visual_slot_slot0_image"]);
check(slot0 === null, "slot-0 without anchor must render no continuity badge");
const explicitSlot = visualSlotContinuityBadge(
  byCase["visual_slot_slot1_explicit_i2v"]);
check(explicitSlot !== null && explicitSlot.kind === "i2v-chain"
      && explicitSlot.explicit === true
      && explicitSlot.text.indexOf("Slot 1") >= 0
      && explicitSlot.sha256 === null,
      "explicit slot-1 badge projection wrong: " + JSON.stringify(explicitSlot));
const failedLeg = visualSlotContinuityBadge(
  byCase["leg_error_slot2_explicit_anchor"]);
check(failedLeg !== null && failedLeg.kind === "i2v-chain"
      && failedLeg.explicit === true
      && failedLeg.text.indexOf("Slot 2") >= 0,
      "leg_error explicit anchor badge projection wrong: " + JSON.stringify(failedLeg));

if (failures > 0) {
  console.error("W3 node harness failures: " + failures);
  process.exit(1);
}
console.log("cross-layer node harness passed: frame_matrix="
  + FIXTURE.frame_matrix.length + " continuity_badges=3");
""".replace("__FIXTURE__", fixture_json)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "w3_cross_layer.mjs"
            path.write_text(harness, encoding="utf-8")
            result = subprocess.run([node, str(path)], capture_output=True,
                                    text=True, timeout=60)
        self.assertEqual(result.returncode, 0,
                         f"W3 node harness failed:\n{result.stderr[-2000:]}")
        self.assertIn("cross-layer node harness passed", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
