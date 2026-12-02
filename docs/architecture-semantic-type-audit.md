# Architecture, Semantic-vs-Type Separation and Cross-Layer Contract Audit — W7

- Branch: `work/arch-w7-types-contracts-ci` (base `c839ba87`)
- Date: 2026-12-02
- Scope: the five layers of the umminfer stack at the W7 tree (base + W7
  working-tree changes). W6 (`work/arch-w6-oneshot-semantics`) is a parallel
  wave on the same base with no integrated commits at audit time; its scope is
  referenced as pending integration, not audited as present.
- Method: every claim below carries a `file:line` anchor read from the tree.
  A parallel five-layer read-only fan-out collected evidence; the W7 diff was
  adversarially reviewed; all anchors used in this document were re-checked
  against the final tree. Verification results are in the closing section.

## 1. Conclusion

The stack has a stable five-layer shape with one shared wire-value type
(`umminfer::Value`, `include/umminfer/proto/wire.hpp:40`) and a fixture-driven
cross-layer contract (`tests/fixtures/w3_cross_layer_wire.json`) locked by
Python, C++ and Swift tests. W7 removes the last hand-duplicated wire rule set
for `video_url.frame_selection` by introducing one header-only source of
truth (`include/umminfer/proto/frame_selection.hpp`), moves the stranded
`narrative.continuity_mode` / `style_anchor` wire validation into
`validate_submission`, and fixes the macOS CI crash in the Swift audio player
with a CoreAudio output-device preflight.

The audit found no remaining wire-type rule duplication across the four C++
gates. Remaining items are deliberate boundaries or tracked follow-ups: the
SHA-256-sealed prompt translation unit, the deployed qwen38 launcher's
`--max-new-tokens 96` versus the C++ stage default 256, the nlohmann/`Value`
dual representation at the HTTP edge, and the transitional duplicate
narrative validation in `UnifiedEngine::submit` that the W6+W7 integration
must delete.

## 2. Layering model

```
┌──────────────────────────────────────────────────────────────────────┐
│ Clients (wire consumers/producers)                                   │
│  web/index.html (6094 lines: JS contract + UI + session export)      │
│  clients/ummmlx (Swift 6 / macOS 14: UnifiedStream decode, ChatModel │
│  controls, SessionExport, LiveAudioStreamPlayer)                     │
└───────────────▲──────────────────────────────────┬───────────────────┘
                │ JSON over HTTP/SSE (OpenAI shape) │ JSON / fixture
┌───────────────┴──────────────────────────────────▼───────────────────┐
│ Serve boundary (C++)                                                 │
│  openai_api.cpp (routes, exception→status)                           │
│  openai_chat.cpp (chat handler, body json→Value, SSE)                │
│  openai_helpers.cpp (unified_input_parts wire gate, event serializer)│
│  realtime_api.cpp (WebSocket boundary)  early_warmup.hpp (W4 warmup) │
└───────────────▲──────────────────────────────────┬───────────────────┘
                │ umminfer::Value (msgpack)         │
┌───────────────┴──────────────────────────────────▼───────────────────┐
│ Pipeline core (C++)                                                  │
│  unified_schema.hpp/.cpp  = Wire/Type Contract (stateless parse,     │
│    validate, build payloads, artifact slicing)                       │
│  unified.hpp/.cpp (2260 lines) = Orchestration (engine state, locks, │
│    Record, legs, dispatch, lifecycle)                                │
│  narrative_route.hpp (372) = pure multilingual Semantic Policy        │
│  narrative_parser.* = streaming marker parsing (pure)                │
│  narrative_prompt.cpp (55, SHA-256 sealed) = director prompt text    │
└───────────────▲──────────────────────────────────┬───────────────────┘
                │ Stage protocol: Value over ZMQ/msgpack               │
┌───────────────┴──────────────────────────────────▼───────────────────┐
│ Native stages (C++/CUDA)            │ Python external stages         │
│  native/stage_cli/stage_common.*     │  python/umminfer_service.py    │
│   (Value→Work adapters, shared SSOT)  │   (ZMQ Stage coordinator)     │
│  *_stage.cpp (CLI protocol)          │  umminfer_h3_image_stage.py    │
│  native/video, native/qwen38,        │  umminfer_h3_video_stage.py    │
│  native/omni, native/tts, native/asr │  umminfer_flux2_stage.py       │
│   (inference runtime / CUDA)         │  umminfer_video_stage.py       │
│                                      │   (diffusers/torch runtime +   │
│                                      │    device shims)               │
└──────────────────────────────────────┴────────────────────────────────┘
        Cross-cutting contract locks:
        tests/fixtures/w3_cross_layer_wire.json
        tests/cross_layer_schema_contract_test.py (Python)
        tests/unified_contract_test.cpp (C++ zig suite)
        clients/ummmlx/Tests/.../CrossLayerSchemaContractTests.swift
        .github/workflows/test.yml (Ubuntu contract + macos-15 Swift)
```

### Responsibility matrix

| Layer | Owns | Must not own | Primary contract surface |
|---|---|---|---|
| Wire types | `Value` variant schema, `ProtocolError`, pack/unpack; frame-selection rules and wording (W7 SSOT) | heuristics, state, I/O | `include/umminfer/proto/wire.hpp:40`; `include/umminfer/proto/frame_selection.hpp:87` |
| Serve boundary | HTTP/WS parsing, nlohmann JSON, status mapping, SSE event serialization, request admission shape | model semantics, stage execution | `src/serve/openai_helpers.cpp:201` (`unified_input_parts`), `:57` (`json_to_value`) |
| Pipeline contract | Stateless validation of `Value` requests, payload construction, artifact byte slicing | locks, `Record`, threads | `src/pipeline/unified_schema.cpp:87` (`validate_submission`) |
| Pipeline orchestration | Engine lifecycle, mutex/state, legs, stage dispatch, telemetry, retries | wire rule definition (should call contract) | `src/pipeline/unified.cpp:235` (`UnifiedEngine::submit`) |
| Semantic policy | Deterministic multilingual routing, cardinality cues, opening readiness | engine/coordinator types, I/O | `src/pipeline/narrative_route.hpp` (`narrative_semantic_route`) |
| Prompt text | Director system prompt strings | validation, routing | `src/pipeline/narrative_prompt.cpp:6` (sealed) |
| Native stage adapters | `Value` → typed `Work` structs, flag parsing, result `Value` maps | HTTP, engine orchestration | `native/stage_cli/stage_common.cpp:79` |
| Inference runtime | CUDA/diffusers/tokenizer/decoder execution | wire validation (consumes Work) | `native/video/wan_dit.hpp`, `native/qwen38/*`; `python/umminfer_*_stage.py` |
| Clients | Wire decoding, UI controls, local jitter/playback, session export | server policy | `web/index.html` frame markers; `clients/ummmlx/Sources/ummmlx/UnifiedStream.swift` |

The separation is real in the code: `unified_schema.cpp` has no engine state and
is compiled into the core library and the contract test binary;
`narrative_route.hpp` is a header-only pure classifier with no engine includes;
the native stage host tests (`native/stage_cli/stage_common_test.cpp`) parse
wire `Value` maps without CUDA or models; the Python stages separate the ZMQ
entry from the diffusers runtime (see §5).

## 3. W7 changes and the boundary violations closed

### 3.1 `video_url.frame_selection`: four hand-copied validators → one SSOT

Before W7 the same rule set and error strings were copied in four translation
units with subtly different traversal styles:

1. `src/pipeline/unified_schema.cpp` (engine `Value` gate, throws
   `ProtocolError`);
2. `src/serve/openai_helpers.cpp` (nlohmann JSON HTTP gate, returns
   `bool` + `error`);
3. `native/stage_cli/stage_common.cpp` (native stage `Value` parser, throws via
   `bad()`);
4. `src/client/openai.cpp` (typed `client::VideoFrameSelection` SDK gate,
   throws `Error(kConfig, ...)` with a `message N` prefix and divergent
   wording).

The frozen contract: `policy ∈ {"uniform","temporal"}`; only
`policy/motion_threshold/scene_threshold/max_frames` allowed; `max_frames`
must be a strict integer in `{4,8,16}` (float literal `4.0` and leading-zero
`"04"` rejected at the wire/UI layer); `uniform` rejects temporal thresholds;
`motion_threshold`/`scene_threshold` are finite numbers in `[0,1]`. The matrix
is `tests/fixtures/w3_cross_layer_wire.json:244` (`frame_matrix`, 18 cases).

W7 adds `include/umminfer/proto/frame_selection.hpp` (header-only, C++20):

- `FrameSelectionSpec` (`frame_selection.hpp:48`) with `policy`,
  `optional<int64_t> max_frames`, `optional<double> motion/scene_threshold`;
- `is_valid_frame_selection_budget` (`frame_selection.hpp:33`) and
  `is_valid_frame_selection_threshold` (`frame_selection.hpp:38`) as the only
  rule bodies; `is_valid_policy` (`:43`);
- canonical message constants/builders (`frame_selection.hpp:57-84`) carrying
  the exact historical strings;
- `validate_and_parse_frame_selection(const Value&, FrameSelectionSpec&,
  std::string&)` (`frame_selection.hpp:87`) implementing the gate in the
  historical precedence order (object → policy → allowed fields → budget
  type/value → uniform cross-rule → thresholds).

The repository's `Value` type lives in `umminfer/proto/wire.hpp:40`; no
`umminfer/proto/value.hpp` exists (the W7 brief's include name was a
presumption; the header includes the actual `wire.hpp`). Include paths resolve
in both build systems: Zig adds `include/` (`build.zig:4`) and the CMake stage
targets export `${UMM_ROOT}/include` (`native/stage_cli/CMakeLists.txt:62`).

Call sites after W7:

- Engine schema: the 48-line inline block is replaced by one validator call
  (`src/pipeline/unified_schema.cpp:201-210`), throwing `ProtocolError` on the
  canonical message.
- Native stage: `parse_frame_selection` (`native/stage_cli/stage_common.cpp:79-105`)
  calls the same validator and maps the spec onto `VideoFrameSelectionWork`
  (`native/stage_cli/stage_common.hpp:90-97`), preserving the historical
  defaults `max_frames=8`, `motion_threshold=0.02`, `scene_threshold=0.25` for
  omitted fields and `temporal = (policy=="temporal")`.
- HTTP boundary: the nlohmann traversal remains (transport adapter) but every
  rule and message now comes from the header
  (`src/serve/openai_helpers.cpp:295-345`). Edge behavior is unchanged,
  including the unsigned-64 budget path: `budget.get<int64_t>()` wraps
  `uint64_t::max` to `-1` and the shared budget predicate rejects it, so the
  `tests/unified_contract_test.cpp:11979-11983` overflow matrix still gets
  HTTP 400.
- Typed client: `validate_message_parts` (`src/client/openai.cpp:215-253`)
  uses the shared predicates and canonical message bodies. The client keeps
  its `message <index>` prefix because this gate runs SDK-side before
  serialization; the old client-only wording (`"video frame_selection..."`,
  `"rejects temporal thresholds"`, the combined plural threshold message) had
  no test pin and is now the canonical `video_url.frame_selection...` body.
  Serialization (`content_part_json`, `src/client/openai.cpp:156-169`) is
  untouched, so the exact wire JSON asserted by
  `tests/client_media_cli_e2e.py:623-647` is unchanged.

The Python lock `tests/cross_layer_schema_contract_test.py` is updated to pin
the consolidation itself: the header must own the rule bodies and strings,
each of the four sites must include the header and reference the shared
symbols, and no site may retain the private guard
`parsed != 4 && parsed != 8 && parsed != 16`.

### 3.2 Narrative continuity fields stranded in the engine submit

`validate_submission` validated four `narrative` fields
(`enabled`, `visual_mode`, `max_slots`, `allow_text_only`) while
`continuity_mode` and `style_anchor` were parsed a second time inside
`UnifiedEngine::submit` (`src/pipeline/unified.cpp:239-270`). That placed
wire-type validation inside the orchestration translation unit and meant the
schema contract and the engine could drift.

W7 moves the exact rules into the Wire/Type Contract:

- `ValidatedSubmission` gains `narrative_continuity_mode = "off"` and
  `narrative_style_anchor` (`src/pipeline/unified_schema.hpp:45-50`).
- `validate_submission` now parses both fields
  (`src/pipeline/unified_schema.cpp:319-349`) with byte-identical messages:
  - `narrative.continuity_mode must be 'off', 'prompt_anchor', or 'i2v_chain'`
    (`unified_schema.cpp:329-331`);
  - `narrative.style_anchor must be a string` (`:337`);
  - `narrative.style_anchor must be at most 256 UTF-8 bytes` (`:342-344`),
    using the same ASCII-whitespace trim (`unified_schema.cpp:22-28`) and the
    same 256-byte bound as the sealed engine copy
    (`src/pipeline/unified.cpp:24,31-36`);
  - omitted explicit mode with a non-empty trimmed anchor implies
    `prompt_anchor` (`unified_schema.cpp:347-349`).

`src/pipeline/unified.cpp` is intentionally not modified (W7 ownership
forbids it). Its transitional copy still runs after `validate_submission` and
recomputes the same local values for the `Record`
(`src/pipeline/unified.cpp:317-318`); because the rules and messages are
identical, behavior and error precedence are unchanged. The Coordinator
integration with W6 deletes the redundant copy and consumes
`parsed.narrative_continuity_mode` / `parsed.narrative_style_anchor`.

The header comment now separates the Wire/Type Contract section
(`unified_schema.hpp:16-20`) from the `narrative_director_prompt` declaration,
with an explicit note that the declaration stays in this header only because
the sealed `src/pipeline/narrative_prompt.cpp:4` includes it.

### 3.3 macOS CI crash: SIGTRAP in `AVAudioEngine` on headless runners

CI run `46835057319` (main push 2026-12-02T07:43:56Z): the Ubuntu `contract`
job succeeded; the `ummmlx-swift` job (`macos-15`,
`.github/workflows/test.yml:72-87`) failed. The job log shows
`error: Exited with unexpected signal code 5` immediately after
`JitterPlaybackTests.testBurstDeliveryKeepsTheDefaultCushion` started (job
`143301342636` log, 2026-12-02T07:45:20Z). Signal 5 is `SIGTRAP`: on a
virtualized runner with no audio hardware, evaluating
`AVAudioEngine().outputNode.outputFormat(forBus: 0)`
(`clients/ummmlx/Sources/ummmlx/AudioPlayback.swift` old `configureEngine`)
triggers a CoreAudio/AVFoundation fatal assertion before any Swift `catch`
can run.

W7 fix (`clients/ummmlx/Sources/ummmlx/AudioPlayback.swift`):

- `import CoreAudio` (`AudioPlayback.swift:7`);
- `LiveAudioStreamPlayer.hasAvailableOutputAudioDevice()`
  (`AudioPlayback.swift:292-331`) queries
  `kAudioHardwarePropertyDefaultOutputDevice` on
  `kAudioObjectSystemObject` with `AudioObjectGetPropertyData` (global scope,
  `kAudioObjectPropertyElementMain`), rejects `noErr != status` or
  `kAudioObjectUnknown`, then queries
  `kAudioDevicePropertyStreamConfiguration` on the device with
  `kAudioDevicePropertyScopeOutput`, sizes the `AudioBufferList`, and sums
  `mNumberChannels`;
- `configureEngine` calls `guard Self.hasAvailableOutputAudioDevice() else {
  return false }` at its top (`AudioPlayback.swift:334`), before
  `AVAudioEngine()` is created or `outputNode` is touched.

The existing test harness already converts a failed engine configuration into
a clean skip: `JitterPlaybackTests.waitForEngine` checks
`player.outputDeviceUnavailable` and throws `XCTSkip`
(`clients/ummmlx/Tests/ummmlxTests/JitterPlaybackTests.swift:18-20`). On a
headless CI runner the three player-path tests now skip instead of crashing
the process; the five hardware-free pure policy tests in
`JitterPolicyTests.swift:8-42` still exercise the jitter math in CI. On a Mac
with an output device the preflight returns true and the real engine path is
unchanged; local verification ran all three `JitterPlaybackTests` to
completion (the 2.5 s slow-gap case included).

## 4. Boundary register

Status key: **W7** = fixed in this wave; **W3/W4** = fixed in earlier
integrated waves on this branch; **W6-pending** = owned by the parallel W6
wave, not present in this tree; **trade-off** = deliberate remaining boundary;
**follow-up** = tracked work.

| ID | Boundary issue | Anchor | Status | Disposition |
|---|---|---|---|---|
| BV-01 | `frame_selection` rules/strings copied in 4 C++ gates | `include/umminfer/proto/frame_selection.hpp:87` | **W7** | One header + canonical Value validator; all four sites share predicates/messages |
| BV-02 | Narrative `continuity_mode`/`style_anchor` validation inside engine `submit` | `src/pipeline/unified.cpp:239-270` vs `src/pipeline/unified_schema.cpp:319-349` | **W7** | Rules moved to `validate_submission`; engine copy retained until W6+W7 integration deletes it |
| BV-03 | Swift CI SIGTRAP from `outputNode.outputFormat` on zero-audio runner | `clients/ummmlx/Sources/ummmlx/AudioPlayback.swift:334` | **W7** | CoreAudio preflight before `AVAudioEngine`; tests skip cleanly without device |
| BV-04 | Frame-selection wording parity across three C++ gates was pinned only by source-text regexes | `tests/cross_layer_schema_contract_test.py:228` (old method) | **W3→W7** | W3 aligned strings; W7 replaces regex pins with SSOT-structure pins |
| BV-05 | Artifact chunk descriptors leaked protocol-owned `data/bytes/sha256/telemetry` keys | `src/pipeline/unified_schema.cpp` `slice_artifact_events` filter | **W3** | Stripped at the chunk chokepoint; pinned by `tests/cross_layer_schema_contract_test.py` |
| BV-06 | Terminal legs could emit pending/running for an unstarted TTS aggregate after failure | `src/pipeline/unified.cpp` terminal-legs projection | **W3** | Terminal-state sweep; C++ regression tests registered |
| BV-07 | Semantic routing heuristics lived adjacent to engine dispatch | `src/pipeline/narrative_route.hpp` (header-only pure classifier) | **W2** | Pure `narrative_semantic_route(string_view)` with frozen 40-question suite; engine calls it from `unified.cpp` |
| BV-08 | Raw conversational `user_text` can be forwarded to the image stage by mid-stream early admission | `src/pipeline/unified.cpp` `maybe_semantic_visual_slot_locked` call sites | **W6-pending** | W6 adds `narrative_types.hpp`/`narrative_policy.hpp` and fixes the `"一个"` cardinality false positive; not in this tree |
| BV-09 | Untyped `int narrative_semantic_route` with `static_cast` at the engine Record boundary | `src/pipeline/unified.cpp:325-328` | **W6-pending** | W6 introduces `NarrativeRouteDecision` in `include/umminfer/pipeline/narrative_types.hpp` |
| BV-10 | `narrative_prompt.cpp` digest sealed by the NS-03 test baseline | `tests/ns03_routing_test.py:674`; digest `0c495a88…2dc7b` | **trade-off** | Sealed producer protects the frozen director prompt; the header declaration stays in `unified_schema.hpp` for its include; any signature move requires unsealing |
| BV-11 | Deployed qwen38 VLM launcher caps `--max-new-tokens 96`; C++ stage default is 256 | `service/native-service.json:23,42`; `service/concurrency-stack.sh:58`; `service/native-service.sh:92`; `native/stage_cli/qwen38_stage.cpp:45` | **follow-up** | 96 tokens can truncate a director response carrying up to 6 `[[image/[[video]]` markers plus prose; align launcher budget with narrative `max_slots` or make the stage default narrative-aware. No W7 file owns `service/` |
| BV-12 | HTTP edge uses nlohmann JSON while the engine uses `Value`; two representations bridged by conversion | `src/serve/openai_helpers.cpp:57-80` (`json_to_value`), `:82-112` (`value_to_json`) | **trade-off** | Conversion is the single bridge and is reused by the chat handler (`openai_chat.cpp:732`); the W7 SSOT shares rules/messages but each transport keeps its traversal, which is the lowest-entropy correct boundary |
| BV-13 | Client SDK error strings carry a per-message index prefix and now canonical bodies | `src/client/openai.cpp:218-252` | **trade-off** | Prefix is boundary context (SDK validation before send); canonical message body is shared with the wire gates |
| BV-14 | Python stages carry their own frame/threshold checks in live/verify scripts | `tools/umminfer_showcase.py:160`; `tests/video_temporal_live.py:96` | **follow-up** | These are showcase/live harnesses, not request gates; the authoritative gates are the four C++ sites and the Web/Swift parsers driven by the shared fixture |
| BV-15 | Remote verification container has no Node; the Web JS matrix runs locally | W3/W7 remote runs; `tests/cross_layer_schema_contract_test.py:388` | **trade-off** | The Node harness skips on the SM90 container (`skipped=1`); the same harness runs on macOS Node in this task and in the Ubuntu CI `contract` job |
| BV-16 | Narrative continuity/style rules now exist in five places with identical messages: HTTP mixed gate, W7 schema gate, engine transitional copy, client library gate, CLI flag parser | `src/serve/openai_helpers.cpp:799-836`; `src/pipeline/unified_schema.cpp:319-349`; `src/pipeline/unified.cpp:239-270`; `src/client/openai.cpp:664-678`; `src/client/cli.cpp:837-857` | **follow-up** | W7 scoped the SSOT to `frame_selection` and moved the engine-stranded copy into the schema. The narrative vocabulary needs the same header-level SSOT in the W6+W7 integration, which already deletes the `unified.cpp` copy and introduces `narrative_types.hpp`/`narrative_policy.hpp` |
| BV-17 | `/v1/visual/render` has a second option gate whose `guidance_scale` rule diverges from `parse_video_options`: render accepts any finite non-negative value with message "finite non-negative number"; the chat video gate freezes `[0,30]` and the W3 message | `src/serve/openai_helpers.cpp:1119-1127` vs `:653-661`; field allow-list `:1037-1041` | **follow-up** | Pre-existing route-level duplication; not in W7's four-deliverable scope. Route the render gate through the same option validators or document the intentional looser render contract |
| BV-18 | `ProtocolError` thrown inside `UnifiedEngine::submit` is mapped to HTTP 503 `pipeline_error` on both paths; edge gates map wire violations to 400 before submit | `src/serve/openai_chat.cpp:827-833` (non-stream), `:912-922` (stream); edge `reject` calls `:704`, `:737` | **trade-off** | Every wire rule with an edge copy (frame via `unified_input_parts`, narrative/modalities via `valid_mixed_output`) returns 400. Engine-side throws are defense-in-depth and include server-capability errors such as "image output is not enabled on this server" (`unified_schema.cpp:414-422`), for which 503 is defensible |
| BV-19 | `unified_schema.hpp` includes `umminfer/pipeline/unified.hpp`, which transitively pulls the Coordinator/comm stack and `<zmq.h>`; the stateless contract header is therefore not a lightweight lower kernel | `src/pipeline/unified_schema.hpp:12` → `include/umminfer/pipeline/unified.hpp:40` → `include/umminfer/pipeline/pipeline.hpp:23` → `include/umminfer/comm/comm.hpp:5` | **trade-off** | The new W7 `frame_selection.hpp` itself depends only on the std headers and `proto/wire.hpp`; a future split of `ValidatedSubmission`/wire DTOs into a lower header would remove the upward coupling |
| BV-20 | `validate_submission` mixes pure wire-shape validation with server-capability policy (stage configured?) and cross-field modality checks | `src/pipeline/unified_schema.cpp:390-427` | **trade-off** | The function is the single request contract entry point and receives `UnifiedConfig`; splitting capability checks into the orchestrator is possible but would move the 400/503 boundary |
| BV-21 | Python stages keep four parallel `parse_request` stacks (envelope, validation, capability policy, anchor hashing) and a few hand-mirrored frozen constants without a parity pin | `python/umminfer_flux2_stage.py:550-618`; `python/umminfer_h3_image_stage.py:500-591`; `python/umminfer_video_stage.py:643-745`; `python/umminfer_h3_video_stage.py:693-769`; mirrors `python/umminfer_long_video_fixture.py:39-42` | **follow-up** | The serving path does not duplicate the frame gate (it consumes the C++-validated object); the drift surface is internal Python request parsing and live/fixture oracles. A shared Python contract module with a fixture pin is the later cleanup |
| BV-22 | The Swift session-import path has a fifth frame-selection gate with its own key set and wording (`video_frame_selection.*`, not the wire `video_url.frame_selection.*`) | `clients/ummmlx/Sources/ummmlx/SessionExport.swift:879-928`; Web import mirror `web/index.html:3595-3631,4768-4779` | **trade-off** | This gate validates persisted session-export documents, a different input boundary from the request wire; the shared 18-case fixture and `CrossLayerSchemaContractTests` pin the matrix. A Swift shared parser could reuse `VideoFrameSelectionOptions.parse` but the import error vocabulary is intentionally session-specific |
| BV-23 | The native sampler re-validates policy/budget/thresholds before allocating decode buffers, with its own constants and `std::invalid_argument` messages; the default triple 8/0.02/0.25 is duplicated between the stage DTO and the sampler | `native/qwen38/video_sampling.cpp:83-106`; `native/qwen38/video_sampling.hpp:14-24`; mapping `native/stage_cli/qwen38_stage.cpp:188-194`; stage defaults `native/stage_cli/stage_common.hpp:93-97` | **clean-separation** | Defense-in-depth at the inference-runtime boundary is correct (the runtime must not trust every caller); the constants are deliberately hard ceilings. The W7 SSOT owns the wire gate; the runtime gate stays independent |
| BV-24 | The qwen38 stage rejects a declared `modalities: ["video"]` as "text and image only" while its parser accepts and decodes `video_url` parts with `frame_selection` | `native/stage_cli/stage_common.cpp:141-144` (modality claim) vs `:203-205,272-273` (video_url parse); `native/stage_cli/qwen38_stage.cpp:187-209` | **follow-up** | Pre-existing boundary contradiction between the modality-claim rule and the part rule; W7 did not change either. Needs a product decision on whether qwen38 is a VLM that consumes video frames |
| BV-25 | The optional omni stage uses the lenient parser and accepts `video_url`/`frame_selection` but its compute path never consumes video | `native/stage_cli/stage_common.cpp:272-273`; `native/stage_cli/omni_stage.cpp:131-143`; launcher config `service/native-service.json:36-43` | **follow-up** | Accepted-and-ignored input is a silent capability gap; either wire the video leg or reject video parts in `parse_omni_work` |
| BV-26 | Style-anchor whitespace trimming differs by layer: C++ trims ASCII ` \t\r\n` (matching the sealed engine copy), Swift uses `.whitespacesAndNewlines` and Web uses `String.trim` (Unicode-aware) | `src/pipeline/unified_schema.cpp:22-28,340-344`; `clients/ummmlx/Sources/ummmlx/ChatClient.swift:219-223`; `web/index.html:3662-3667` | **trade-off** | W7 preserved byte-identical C++ behavior to `unified.cpp`; clients normalize before send, so the divergence only affects raw third-party clients padding the anchor with Unicode spaces at the 256-byte edge |
| BV-27 | Selecting continuity `off` while a non-empty `style_anchor` is set omits `continuity_mode` on the wire, and the server rule upgrades the mode to `prompt_anchor` | `web/index.html:3691-3696`; `clients/ummmlx/Sources/ummmlx/ChatClient.swift:605-612`; server rule `src/pipeline/unified_schema.cpp:347-349` | **clean-separation** | This is the specified W7 rule (anchor implies prompt_anchor); the client omission is what makes the rule reachable. Documented here so the behavior is not read as a bug |

## 5. Layer observations

### 5.1 C++ Pipeline

- `unified_schema.cpp` (735 lines after W7) is the stateless contract layer:
  `validate_submission` (`:87`) throws `ProtocolError` for every wire violation;
  the `build_*_inputs` helpers construct downstream payloads;
  `slice_artifact_events` enforces per-leg/aggregate byte caps
  (`kMaxArtifactImageBytes` etc.) and strips internal keys from descriptors.
- `unified.cpp` (2260 lines) is the orchestration layer: `UnifiedEngine::submit`
  (`:235`) owns admission, the mutex, the `Record`, stage dispatch and the
  transitional narrative validation (BV-02). It includes the schema header and
  calls `unified_detail::validate_submission` (`:236-237`).
- `narrative_route.hpp` (372 lines) is pure semantic policy: multilingual
  keyword/cardinality classification with no `UnifiedEngine`/`Coordinator`
  dependency. W6's BV-08/BV-09 work targets this file and `unified.cpp`; W7
  does not touch it (sealed ownership list).
- `narrative_prompt.cpp` is 55 lines and defines only
  `narrative_director_prompt`; its SHA-256 is pinned through the NS-03
  baseline-source mechanism (`tests/ns03_routing_test.py:127-156,674`).

### 5.2 C++ Serve

- `openai_helpers.cpp` (1207 lines) hosts the HTTP wire gate
  `unified_input_parts` (`:201-424`), whose whole body is wrapped in
  `try/catch (const std::exception&)` (`:419-422`) so any conversion error
  becomes a `bool false` + message and the chat handler calls `reject(error)`
  (`src/serve/openai_chat.cpp:736-739`), mapping to HTTP 400.
- The event serializer `unified_event_json` emits the frozen envelope key set
  pinned by `tests/cross_layer_schema_contract_test.py:67-72` and
  `tests/unified_contract_test.cpp:15861` (`test_w3_cross_layer_unified_wire_surface`).
- `openai_api.cpp` (559 lines) owns route registration and exception mapping;
  `realtime_api.cpp` (1696 lines) is the WebSocket boundary with its own
  frame handling; `early_warmup.hpp` (197 lines, W4) owns held early-warmup
  policy and is header-only. W7 needed no change to `early_warmup.hpp`.

### 5.3 C++ Native stages

- `stage_common.hpp` (274 lines) defines the `Work` shapes and declares the
  parsers; it includes `umminfer/proto/wire.hpp` (`:20`), so the Value
  contract is available to every stage.
- `stage_common.cpp` (873 lines after W7) contains the Value→Work adapters.
  The frame adapter now delegates to the SSOT (§3.1). The parsed
  `VideoFrameSelectionWork` is consumed by `native/qwen38/video_sampling.*`
  and `video_input.*` for temporal keyframe selection; the 4/8/16 budget maps
  to the selected-frame count.
- The Stage CLI (`native/stage_cli/main.cpp`) speaks the line/flag and
  ZMQ/msgpack protocol; each `*_stage.cpp` parses its `Work`, invokes the
  runtime, and returns a result `Value` via `stage_common` result builders.
  Host CTest covers parsing and flags without CUDA (11 tests in the W7 remote
  run, including `stage_common_test`); CUDA allocator tests are gated behind
  `UMM_STAGE_CUDA=ON` and `CUDA_ARCHITECTURES=90`
  (`native/stage_cli/CMakeLists.txt`).
- Token budget mismatch BV-11 is the one concrete contract-vs-runtime
  configuration drift found in this layer.

### 5.4 Python external stages

- `python/umminfer_service.py` (840 lines) is the Stage coordinator: ZMQ
  sockets, stage subprocess lifecycle and request dispatch. It is sealed for
  W7 and was not modified.
- The four model stages separate wire framing from the runtime:
  - `python/umminfer_flux2_stage.py` (893 lines) and
    `python/umminfer_video_stage.py` (1028 lines) own their msgpack framing
    (`packb`/`unpackb` at `umminfer_flux2_stage.py:94-98` and
    `umminfer_video_stage.py:91-95`) and a persistent ZMQ stage class
    (`:398` and `:488`); request jobs are decoded at `umminfer_video_stage.py:433,454`.
  - `python/umminfer_h3_image_stage.py` (678 lines) and
    `python/umminfer_h3_video_stage.py` (915 lines) use the shared stage
    runner shape (`__init__(self, name, recv_endpoint, coordinator_endpoint,
    abort_endpoint, ...)` at `:492` and `:678`; H3 video `main` at `:864`
    parses `--recv` at `:867`).
  - Device setup is localized and CUDA-only in these stages: availability and
    GPU-range guards (`umminfer_h3_image_stage.py:302-314`,
    `umminfer_h3_video_stage.py:474-480`, `umminfer_flux2_stage.py:282-289`,
    `umminfer_video_stage.py:269-275`), explicit `torch.device(f"cuda:{gpu}")`
    and `torch.cuda.set_device`, pipeline `from_pretrained`
    (`umminfer_h3_image_stage.py:343`, `umminfer_h3_video_stage.py:495`,
    `umminfer_flux2_stage.py:295-298`, `umminfer_video_stage.py:284-297`) and
    `pipe.to(device)` (`umminfer_flux2_stage.py:308`,
    `umminfer_video_stage.py:302`), with `empty_cache` cleanup in finally
    paths. The cross-device shims do not parse or reshape the ZMQ protocol;
    the wire dict is converted to explicit parameters before the runtime call.
    The H3 image stage also isolates resolved-index loading
    (`umminfer_h3_image_stage.py:199,334`) and a CPU contract-stub path
    (`:352` comment) from model loading.
- Python-side frame logic in live/showcase scripts (BV-14) is not a request
  gate; the service forwards the C++-validated `frame_selection` object to the
  native/Python video stages.

### 5.5 Clients

- `web/index.html` (6094 lines) contains the Web frame contract inside the
  `VIDEO_FRAME_SELECTION_BEGIN/END` markers: `parseVideoFrameSelection`
  implements the UI text contract (rejects non-numeric budget text,
  `4.0`, leading zeros) and `videoURLPart` serializes the canonical wire
  object; the same markers are executed by the Python Node harness over the
  18-case fixture matrix
  (`tests/cross_layer_schema_contract_test.py:395-425`). The narrative
  continuity projector lives in `NARRATIVE_CONTINUITY_BEGIN/END`.
- The Swift package has 13 test files and 167 test cases (local
  `swift test`, 2026-12-02). `CrossLayerSchemaContractTests.swift` consumes
  the same fixture; `UnifiedStream.swift` decodes the envelope;
  `SessionExport.swift` carries the cross-schema markers
  (`umminfer-session-export-v1` and the Web `umminfer-web-session-export-v1`).
- The audio player's jitter policy is a pure struct (`AudioPlayback.swift:41-80`)
  with five dedicated hardware-free tests (`JitterPolicyTests.swift`); the
  `LiveAudioStreamPlayer` path is covered by three integration tests that
  skip without an output device (§3.3).

## 6. Verification

All C++/Zig/Python execution for W7 ran on the remote SM90 build host inside
its isolated development container, in the private workspace
`/tmp/w7-types-review` (fresh sync; SHA-256 of all seven modified files and
the new header matched the local worktree byte-for-byte). The macOS-only Swift
package ran locally. No live resident stack or other workspace was touched;
the host/container identifiers and toolchain paths are operational detail
recorded only in the non-committed task report.

| Check | Location | Result |
|---|---|---|
| `swift test` (`clients/ummmlx`) | local macOS | **167/167 passed, 0 failures** (5.18 s); JitterPlayback 3/3 ran on the local audio device; JitterPolicy 5/5 |
| `python3 -I tests/cross_layer_schema_contract_test.py` (with Node harness) | local macOS | **Ran 12 tests — OK** (Node frame matrix + continuity badges executed) |
| `python3 -I tests/cross_layer_schema_contract_test.py` | remote `/tmp/w7-types-review` | **Ran 12 tests — OK (skipped=1)** (Node absent in container), exit 0 |
| `cmake -S native/stage_cli -B /tmp/w7-stage-host-build && ctest --output-on-failure` | remote container | **11/11 tests passed, 0 failed**; `stage_common_test` compiled the W7 SSOT path and passed |
| `zig build test -Ddeps-prefix=<remote pinned deps> -Dcurl-prefix=<remote curl prefix>` (pinned Zig toolchain on the SM90 host) | remote `/tmp/w7-types-review` | **`ZIG_EXIT=0`**, log `FAIL:`/`error:` count 0 (310 log lines); the `unified_contract_test` binary exits non-zero on any `g_failures`, so the full C++ contract suite — including the frame 400 matrix, `test_w3_cross_layer_unified_wire_surface` and `test_narrative_continuity_http_and_engine` — passed, plus `voice_client_test`, `REALTIME_COORDINATOR_STRESS`, ECHO_VAD and the build-wired Python self-checks |
| `zig build` (install `zig-out/bin/umm-infer`) | remote `/tmp/w7-types-review` | **RC=0**, binary 73,952,400 bytes with the W7 changes |
| `python3 -I tests/client_media_cli_e2e.py zig-out/bin/umm-infer` | remote `/tmp/w7-types-review` | **13/13 passed, RC=0**; `test_chat_video_input` verifies exact temporal/uniform wire JSON and rejection (exit 2, no HTTP) of budgets `3/17/4.0/true/0/-4` against the rebuilt client gate |
| `python3 -I tools/run_offline_python_tests.py` (bare synced tree) | remote `/tmp/w7-types-review` | **43 passed / 5 failed / 13 skipped**. All five file failures were diagnosed as sync-environment, not W7: `ablation_runner_test`, `controlled_measurement_test`, `ns_scorecard_test` and `ns08_zero_control_test` shell out to `git rev-parse HEAD` / `git show b23f6fd1…` and the tar sync excludes `.git` (exit 128); `showcase_test`'s three failures are the missing Node binary (`node is required to validate GUI sessions`); its offline self-checks passed (4/4, 5/5 journeys) |
| `python3 -I tools/run_offline_python_tests.py` (isolated workspace with local `git init` commit and the pre-staged portable Node v22.23.4 from `/tmp/ns06-node-22`) | remote `/tmp/w7-types-review` | **47 passed / 1 failed / 13 skipped**. The git-blocked files and `showcase_test` (Node GUI validation included) now PASS; the sole failure is `ns08_zero_control_test.py`, which hard-requires the real baseline object `b23f6fd1f2b3c50165ddcc5cac86dc5aa7723dc4:web/index.html` (`tests/ns08_zero_control_test.py:16,41`) absent from a fresh synthetic git repo — the same documented sync-history baseline accepted in W3/W5. Every W7-related suite passes in both runs: `cross_layer_schema_contract_test`, `web_ui_contract_test`, `ns03_routing_test`, `client_media_cli_e2e` (separate glob) |
| CI run `46835057319` (pre-fix) | GitHub | `contract` success; `ummmlx-swift` failure, signal 5 in `testBurstDeliveryKeepsTheDefaultCushion` (job `143301342636` log 2026-12-02T07:45:20Z) — the defect W7 fixes; the fix is verified locally with 167/167 and the preflight makes the same player-path tests skip cleanly on a zero-audio runner |

Compliance: the W7 diff touches only the owned file list (the new header,
`unified_schema.hpp/.cpp`, `openai_helpers.cpp`, `stage_common.cpp`,
`src/client/openai.cpp`, `AudioPlayback.swift`, the Python contract test, and
this report). A scan for the task's forbidden internal identifiers — remote
host and container names, the internal toolchain directory token, private
container-network addresses, the company name, and local home-directory
path prefixes — over every changed and newly added committed file returns no
match. The operational remote identifiers and exact commands appear only in
the non-committed task report under `/tmp`.
