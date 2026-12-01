# NS-04 W4 streaming early-warmup candidate (Task #95, 2026-12-01)

## Target and honest scope

NS-04 hard gate (north-star-cases.md): echo false-barge rate `0%`, barge-to-silence
`< 300 ms`, barge-to-new-first-audio `< 800 ms`, and `100%` exact
`playback_ack` history truncation with zero stale audio.

Tasks #82/#83 measured the frozen digital-loopback journey (solar → Saturn →
English, three frozen TTS WAVs paced at 100 ms chunks, 400 ms VAD silence,
timed virtual playback) at replay-inclusive barge→new-audio median
`2,878.6 ms` (Task #82) and `2,717.8 ms` for the reverted Task #83 candidate.
The decomposition is fixed by those reports:

| Component (first Saturn barge) | Median ms | Owner |
| --- | ---: | --- |
| Barge → cancel / digital silence | ~4.4 / ~1.5 | existing VAD + cancellation (already `<300`) |
| Barge → speech stopped, input replay included | ~2,210 | paced utterance duration + 400 ms endpoint |
| Speech stopped → ASR final | ~46–87 | full-turn ASR |
| ASR final → new public audio | ~421–622 | VLM first sentence + TTS first frames |

The ~2.2 s replay term is the real-time duration of the user's own interruption
recording plus the endpoint window. No server-side change can produce the correct
Saturn answer before the words "土星环" have been transcribed. The W4 candidate
therefore attacks the server-controlled waiting chain that sits AFTER the
incremental preview is available: it starts the VLM→TTS response on a stable
preview and overlaps generation with the remaining endpoint/final-ASR window,
while keeping every speculative frame server-side until the authoritative final
transcript confirms the same command.

This branch contains the implementation and deterministic host/contract
regressions. The SM90 paired timing/SSIM-style live rerun and physical
microphone/speaker acoustic evaluation remain `NOT_RUN` (SM90 scheduling waits
for the W1 five-card deployment; this task did not occupy a GPU).

## Design: `EarlyWarmupGate` + held provisional response

New header-only pure policy `src/serve/early_warmup.hpp`
(`umminfer::serve_detail::EarlyWarmupGate`):

- Feeds cumulative text of completed ASR **preview** results (the existing
  200 ms-window preview path in `realtime_api.cpp`).
- Arms only after **two consecutive identical normalized complete previews**
  (Task #83 required three byte-identical previews; the third cycle cost
  ~300–500 ms). A complete command is valid UTF-8, one line, 4–96 codepoints,
  no U+FFFD, and ends with terminal punctuation (`。！？!?`).
- Normalization trims ASCII/ideographic whitespace, maps ASCII `,` to `，`, and
  canonicalizes terminal punctuation (`。！？!?` → `。`), so preview-window and
  full-turn transcriptions with punctuation variants compare equal. Word
  differences still reject.
- `confirm_final(text)` accepts the provisional response only on normalized
  identity with the armed command.

`src/serve/realtime_api.cpp` integration:

- `RealtimeSession` gains `warmup_held`, `warmup_eligible_text`,
  `held_outbound` and a per-session `EarlyWarmupGate`.
- `maybe_arm_warmup()` runs from the preview-completion poll branch. On
  eligibility it calls the existing `start_response()` with the eligible text,
  so the provisional response uses the normal UnifiedEngine path: canonical
  session history, `realtime_playback_ack` cursors, VLM→TTS legs, cancellation
  and telemetry. It then sets `warmup_held`.
- `send()` routes every frame whose `response_id` equals the held response into
  `session->held_outbound` instead of the socket queue. The client never sees
  the provisional response id, text or audio. Echo-reference pushing is
  unchanged; on revision the reference ring is reset by the existing
  cancellation path.
- When the authoritative final ASR completes:
  - confirm → `commit_warmup()` clears the hold and appends the serialized held
    frames to `session->outbound` in original order, then wakes the writable
    callback. The final `transcription.segment` and `transcription.completed`
    are sent first, so wire order stays transcription-final → response events.
    No second VLM/TTS submission happens (Task #83's "exact final retains one
    response" property).
  - mismatch → `abort_warmup()` drops held frames and calls
    `cancel_and_release_response()` (engine `cancel()`, NOT
    `cancel_realtime_barge_in()`), which records **no** session history turn;
    the ordinary `start_response(final_text)` path then runs exactly as before.
- `on_speech_started()` silently aborts a still-held warmup if a new onset
  arrives before confirmation, so the generic barge-in/history path never
  records a speculative command.
- `reset_turn()` resets the gate at every turn boundary.

History safety follows the engine's lazy recording contract
(`UnifiedEngine::record_realtime_history_locked`, `src/pipeline/unified.cpp`):
a submitted response writes session history only at barge-in cancellation or
final playback completion. The committed warmup is the single response for the
turn and is acknowledged at the exact played cursor, so `playback_ack`
truncation semantics are unchanged. The revision path cancels via `cancel()`
and writes nothing.

Echo false-barge safety is untouched: warmup is only reachable after
`EchoRobustVad`→`EnergyVad` emits `kSpeechStarted` and after ASR previews
complete. The existing echo controls remain green: synthetic
`ECHO_VAD_SYNTHETIC` 0/100 and delay-jitter 0/1000 false starts, and the wire
echo-only fixture `REALTIME_ECHO_WIRE echo_only_false_barge_ins=0/50`.

## Deterministic regression coverage

- `tests/unified_contract_test.cpp`
  - `test_early_warmup_gate_policy()`: normalization, two-preview arming,
    stability reset on growing text, terminal-punctuation and UTF-8/line/length
    negatives, final confirm/reject, reset, frozen English command.
  - `run_realtime_early_warmup_wire_subtests()` runs on the single production
    `RealtimeApi`/libwebsockets context used by the other realtime wire suites
    (the Homebrew lws 4.5.7 second-context teardown bug):
    - **Commit scenario**: two 6400-byte (200 ms) voiced windows produce two
      distinct `realtime-preview-*` ASR submits with the frozen Saturn command;
      the warmup VLM submit carries exactly that command and exists before the
      endpoint final ASR (`h.no_submit` negative drain). Scripted VLM/TTS
      output is held: after a bounded scheduling window the client has zero
      `audio.delta`/`response.text.delta` for the provisional id. The 100 ms
      silence tail commits the final ASR with the same text; the flushed first
      `audio.delta` carries the exact scripted 4 PCM bytes and response frames
      order after `transcription.completed`. Full VLM/TTS completion and final
      playback ACK record the turn; the next English turn's VLM prompt contains
      exactly `[Saturn command, full Saturn answer, English switch]`.
    - **Revision scenario**: the final transcript revises the command
      (`…木星环。`); the provisional id never reaches the client (no event of
      any type), the abort frame is drained by the next `vlm_recv` read, and the
      fallback VLM submit carries the revised text and completes normally.
- `tests/realtime_stress_test.cpp`: `test_early_warmup_gate_policy()` runs in
  the `realtime_stress_test` binary alongside the client VoiceClient stress
  journey (which stays green unchanged).
- `tests/ns04_replay_lifecycle_test.py` (the required NS-04 offline gate) is
  unchanged and still passes: it pins the scorecard rule that a post-ASR pass
  cannot hide the replay-inclusive full-path failure and retains the Task #83
  incremental hard-failure gates.

No wall-clock `<800 ms` assertion is added to the C++ suite (the harness has
no clock seam and house convention forbids elapsed-time assertions); the
latency compression is proven structurally: warmup VLM/TTS submission precedes the
final ASR and held first PCM flushes in the same poll after confirmation,
removing the serial ASR-final→VLM→TTS-first-audio chain from the critical path
on the confirmed intent.

## Expected live effect and remaining measurement

On the frozen Task #82/83 journey the W4 candidate should remove the
post-confirmation generation wait from the barge→new-audio path for the exact
command case (the warmup starts at the second stable preview, one cycle
earlier than Task #83's third-preview rule, and its first PCM is buffered). The
remaining floor on that digital schedule is the spoken-command duration plus
endpoint wait (~2.2 s anchor), which is a property of the paced replay, not of
the server chain. The NS-04 `<800 ms>` product metric is anchored at real user
speech onset in the physical scenario and must be re-measured with the frozen
W4 harness on SM90 plus real microphone/speaker echo; that run is scheduled
after W1. The deterministic suites here gate correctness and the overlap
mechanism, not the final wall-clock number.

## Remote verification (2026-12-01)

All compilation and tests ran on a remote Linux x86_64 verification container
with the pinned Zig 0.16 toolchain; no local Mac build or test was executed.
The worktree source was synced to an isolated remote directory and built with
the remote toolchain's `zig build test` using its pinned `deps-prefix` and
`curl-prefix` (with the matching `LD_LIBRARY_PATH`).

- `zig build test` exit `0`: the full graph including
  `unified_contract_test` (new gate unit and both wire subtests),
  `realtime_stress_test` (`PASS early_warmup_gate_policy`;
  `REALTIME_STRESS PASS seed=6221112 iterations=3 sessions=6
  scheduler_actions=252 echo_modes=on,off`), `voice_client_test: 20/20
  passed`, and all wired Python suites (21/4/23/12/5/13/10/3/7/13/14/4
  tests, all OK).
- Server-side markers from the wire run match the design exactly:
  scenario A `warmup_arm segment=0 stable=2 chars=33` →
  `response_start request=req-10` → `warmup_commit held_frames=2` →
  `turn_done previews=2 chars=33`, followed by the ordinary English turn
  `chars=18`; scenario B `warmup_arm stable=2` → `warmup_revise
  eligible=33 final_chars=33` → fallback `response_start request=req-13`.
  The unified binary's zero exit code proves every wire `check` (held-frame
  invisibility, exact 4-byte PCM flush, event order, exact 3-role history,
  revision id absence) passed.
- `python3 -I tests/ns04_replay_lifecycle_test.py`: exit `0`, `Ran 7 tests
  ... OK`.

NOT_RUN in W4: physical microphone/speaker echo evaluation and the
wall-clock `<800 ms>` barge metric on real audio; the SM90 live NS-02/NS-04
measurement window is scheduled after the W1 five-card deployment. No GPU
device was touched by these host/contract runs.

## Files

- `src/serve/early_warmup.hpp` (new pure gate)
- `src/serve/realtime_api.cpp` (hold/commit/revise integration)
- `tests/unified_contract_test.cpp` (gate unit + two wire subtests + registration)
- `tests/realtime_stress_test.cpp` (gate policy in the stress binary)
