// SPDX-License-Identifier: Apache-2.0
// W3 cross-layer schema consistency tests.
//
// These tests consume the SAME shared fixture as
// tests/cross_layer_schema_contract_test.py
// (tests/fixtures/w3_cross_layer_wire.json):
//   - every canonical unified SSE envelope is decoded by the real
//     UnifiedDecode parser with its W3 anchor/artifact fields;
//   - the frame-selection rule matrix is executed against the real
//     VideoFrameSelectionOptions.parse mirror of the Web serializer and the
//     C++ validators;
//   - the minimal Web session export is imported by the real
//     SessionExporter importer (Web schema cross-import).
//
// No network, no model, no server.

import Foundation
import XCTest
@testable import ummmlx

final class CrossLayerSchemaContractTests: XCTestCase {
    private struct Fixture {
        let raw: [String: Any]
        let events: [[String: Any]]
        let matrix: [[String: Any]]
        let sessionWeb: [String: Any]
    }

    private func loadFixture() throws -> Fixture {
        var url = URL(fileURLWithPath: #filePath)
        var fixtureURL: URL?
        for _ in 0..<8 {
            url = url.deletingLastPathComponent()
            let candidate = url.appendingPathComponent(
                "tests/fixtures/w3_cross_layer_wire.json")
            if FileManager.default.fileExists(atPath: candidate.path) {
                fixtureURL = candidate
                break
            }
        }
        guard let fixtureURL else {
            XCTFail("could not locate tests/fixtures/w3_cross_layer_wire.json from \(#filePath)")
            throw NSError(domain: "CrossLayerFixture", code: 1)
        }
        let data = try Data(contentsOf: fixtureURL)
        let raw = try JSONSerialization.jsonObject(with: data, options: []) as? [String: Any]
        guard let raw else {
            throw NSError(domain: "CrossLayerFixture", code: 2)
        }
        return Fixture(
            raw: raw,
            events: (raw["unified_events"] as? [[String: Any]]) ?? [],
            matrix: (raw["frame_matrix"] as? [[String: Any]]) ?? [],
            sessionWeb: (raw["session_web"] as? [String: Any]) ?? [:])
    }

    private func jsonData(_ object: Any) throws -> Data {
        try JSONSerialization.data(withJSONObject: object, options: [])
    }

    private func normalizedJSON(_ value: Any) throws -> Any {
        // Round-trip through JSON so NSNumber/NSString comparisons are stable
        // between the fixture and JSONEncoder output.
        let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
        return try JSONSerialization.jsonObject(with: data, options: [])
    }

    func testSharedGoldenUnifiedEventsDecodeWithRealParser() throws {
        let fixture = try loadFixture()
        XCTAssertGreaterThanOrEqual(fixture.events.count, 9)
        var decodedKinds = Set<String>()
        for caseEntry in fixture.events {
            let caseName = caseEntry["case"] as? String ?? "<unnamed>"
            let expectKind = caseEntry["expect_kind"] as? String ?? ""
            let eventObject = try XCTUnwrap(caseEntry["event"] as? [String: Any], caseName)
            let event = try UnifiedDecode.decode(jsonData(eventObject))
            decodedKinds.insert(event.kind.rawValue)
            XCTAssertEqual(event.kind.rawValue, expectKind, "kind mismatch in \(caseName)")
            if let rawRequestID = eventObject["request_id"] as? String {
                XCTAssertEqual(event.requestID, rawRequestID,
                               "request_id must decode on \(caseName)")
            } else {
                XCTAssertNil(event.requestID, "\(caseName) must omit request_id")
            }

            switch caseName {
            case "visual_slot_slot1_explicit_i2v":
                XCTAssertEqual(event.slotID, "slot-1")
                XCTAssertEqual(event.slotIndex, 1)
                XCTAssertEqual(event.mediaType, "video")
                XCTAssertEqual(event.continuityMode, "i2v_chain")
                XCTAssertEqual(event.anchorSlotIndex, 0)
                XCTAssertTrue(event.anchorExplicit)
                // The slot event deliberately carries no digest: the source
                // may still be rendering.
                XCTAssertNil(event.anchorSha256)
            case "artifact_video_slot1_anchored_final":
                let artifact = try XCTUnwrap(event.artifact, caseName)
                XCTAssertEqual(artifact.artifactID, "art-1")
                XCTAssertEqual(artifact.mediaType, "video")
                XCTAssertEqual(artifact.mimeType, "video/mp4")
                XCTAssertEqual(artifact.slotID, "slot-1")
                XCTAssertEqual(artifact.slotIndex, 1)
                XCTAssertEqual(artifact.anchorSlotIndex, 0)
                XCTAssertTrue(artifact.anchorExplicit)
                XCTAssertEqual(artifact.anchorSha256,
                               "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
                XCTAssertEqual(artifact.format, "mp4")
            case "artifact_audio_pcm_stream_chunk":
                let artifact = try XCTUnwrap(event.artifact, caseName)
                XCTAssertEqual(artifact.mediaType, "audio")
                XCTAssertEqual(artifact.mimeType, "audio/pcm")
                XCTAssertEqual(artifact.format, "pcm16")
                XCTAssertEqual(artifact.sampleRate, 24000)
                XCTAssertEqual(artifact.channels, 1)
                // W3 parity: the wire stream_index must reach the Swift model.
                XCTAssertEqual(artifact.streamIndex, 0)
            case "leg_error_slot2_explicit_anchor":
                XCTAssertEqual(event.slotID, "slot-2")
                XCTAssertEqual(event.slotIndex, 2)
                XCTAssertEqual(event.anchorSlotIndex, 1)
                XCTAssertTrue(event.anchorExplicit)
                XCTAssertTrue(event.error.contains("anchor image"))
            case "complete_with_legs":
                XCTAssertEqual(event.legs.count, 3)
                let videoLeg = try XCTUnwrap(event.legs.first { $0.slotID == "slot-1" })
                XCTAssertEqual(videoLeg.stage, "video")
                XCTAssertEqual(videoLeg.state, "completed")
                XCTAssertEqual(videoLeg.slotIndex, 1)
                XCTAssertEqual(videoLeg.anchorSlotIndex, 0)
                XCTAssertTrue(videoLeg.anchorExplicit)
                XCTAssertEqual(videoLeg.anchorSha256,
                               "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
                let ttsLeg = try XCTUnwrap(event.legs.first { $0.stage == "tts" })
                XCTAssertEqual(ttsLeg.state, "completed")
            case "cancelled_terminal_empty_stage":
                XCTAssertEqual(event.kind, .cancelled)
                XCTAssertEqual(event.stage, "")
                XCTAssertTrue(event.isFinal)
            default:
                break
            }
        }
        for kind in ["asr_partial", "asr_final", "vlm_delta", "visual_slot",
                     "artifact", "leg_error", "complete", "error", "cancelled"] {
            XCTAssertTrue(decodedKinds.contains(kind), "fixture did not cover \(kind)")
        }
    }

    func testSharedFrameSelectionMatrixMatchesSwiftParser() throws {
        let fixture = try loadFixture()
        XCTAssertGreaterThanOrEqual(fixture.matrix.count, 15)
        for entry in fixture.matrix {
            let name = entry["name"] as? String ?? "<unnamed>"
            let policy = try XCTUnwrap(entry["policy"] as? String, name)
            let motion = entry["motion_text"] as? String ?? ""
            let scene = entry["scene_text"] as? String ?? ""
            let budget = entry["budget_text"] as? String ?? ""
            let expectOK = entry["ok"] as? Bool ?? false

            if expectOK {
                let selection = try VideoFrameSelectionOptions.parse(
                    policy: policy, motionText: motion, sceneText: scene,
                    budgetText: budget)
                let expectedWire = entry["wire"]
                if let expected = expectedWire as? [String: Any] {
                    let selection = try XCTUnwrap(selection, "\(name): expected a selection")
                    let encoded = try JSONEncoder().encode(selection)
                    let actualObject = try JSONSerialization.jsonObject(with: encoded, options: [])
                    let actualNorm = try normalizedJSON(actualObject)
                    let expectedNorm = try normalizedJSON(expected)
                    XCTAssertTrue((actualNorm as? NSObject)?.isEqual(expectedNorm as? NSObject) ?? false,
                                  "\(name): wire mismatch actual=\(actualNorm) expected=\(expectedNorm)")
                } else {
                    XCTAssertNil(selection, "\(name): expected nil selection (legacy bytes)")
                }
            } else {
                XCTAssertThrowsError(
                    try VideoFrameSelectionOptions.parse(
                        policy: policy, motionText: motion, sceneText: scene,
                        budgetText: budget),
                    "\(name): expected rejection")
            }
        }
    }

    func testSharedWebSessionFixtureImportsThroughSwiftImporter() throws {
        let fixture = try loadFixture()
        let data = try jsonData(fixture.sessionWeb)
        let imported = try SessionExporter.importJSON(data)
        XCTAssertEqual(imported.schema, "umminfer-web-session-export-v1")
        XCTAssertEqual(imported.sessionID, "w3-session")
        XCTAssertEqual(imported.model, "qwen3-unified")
        XCTAssertEqual(imported.turnCount, 2)
        XCTAssertEqual(imported.turns.count, 2)

        let frame = try XCTUnwrap(imported.videoFrameSelection)
        XCTAssertEqual(frame.policy, .temporal)
        XCTAssertEqual(frame.maxFrames, 16)
        XCTAssertEqual(frame.motionThreshold, 0.02)
        XCTAssertEqual(frame.sceneThreshold, 0.25)

        let assistant = try XCTUnwrap(imported.turns.last)
        let slots = assistant.blocks.compactMap { $0.visualSlot }
        XCTAssertEqual(slots.count, 1)
        let slot = try XCTUnwrap(slots.first)
        XCTAssertEqual(slot.slotID, "slot-0")
        XCTAssertEqual(slot.slotIndex, 0)
        XCTAssertEqual(slot.activeKind, "image")
        XCTAssertEqual(slot.continuityMode, "off")
        XCTAssertFalse(slot.anchorExplicit)
    }
}
