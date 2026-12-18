# Roadmap

## Goal

One engine runs VLM and ASR workloads together, on one control plane and one
data plane: a session shared by text, speech, and image turns; one orchestration
path that can plan several model workers for one request; one streaming event
contract; one cancellation path; backpressure at every worker boundary; one
error-propagation contract; and output coordination when a request produces more
than one artifact.

Image and video are optional modalities. They attach as image-understanding,
image-generation, or video workers when a use case needs them, and they do not
block the VLM+ASR main path.

The engine is the existing runtime, extended, not a rewrite. The C++ Coordinator,
ZeroMQ/MessagePack control messages, shared-memory relay, external Python stage
protocol, HTTP/SSE/WebSocket adapters, CLI, and clients stay. A model runs in its
own worker process behind that control plane; the control plane must not learn
model internals.

The architecture figure lives in [README](../README.md#architecture), and the
code-anchored implemented-versus-unverified/planned split lives in
[feature-map.md](feature-map.md). The North-Star end-to-end UMM vision and joint
training/ablation blueprint live in [vision.md](vision.md); this file holds the
phases, their gates, the model plan, and the verification split.

## Phases

Each phase lists a goal, deliverables, and an acceptance gate. A phase is
complete only when every gate row passes on the named hardware. A partial or
unrun case is recorded as `BLOCKED`, `NOT_RUN`, or `NOT_COVERED`, never as
passed. `NOT_RUN` means no run was attempted; `BLOCKED` means a required
external dependency, such as hardware access or credentials, is missing.
[Validation](validation.md) uses `BLOCKED` and `NOT_COVERED` for the same
purpose.

### Current integration status — 2026-11-14

Optional multi-turn session history landed on 2026-11-14. `session_id` remains
a grouping label by default; with `--session-history` and the per-request
`session_history=true` opt-in, prior completed turns of the same session are
prepended to the next VLM prompt. The store bounds, eviction, HTTP 400 contracts,
and the full rule set are tracked in [feature-map.md](feature-map.md#5-会话);
deterministic contract coverage and the real SM90 validation are in
[validation 5d](validation.md#5d-optional-multi-turn-session-history). SM90
multi-turn validation passed on 2026-11-14, including cancel/error exclusion and
the default-off gate; evidence is in
`/tmp/umminfer-phase5-final-sm90-evidence/live/`. Remote `http(s)` image URLs
were validated in the same window with the repository image served from a local
HTTP server.

### Integration status — 2026-11-13 (historical snapshot)

Phases 0–3 were **partial**, not complete, as of this date. The integrated
branch exposed the existing public chat route through `UnifiedEngine` to real
Qwen ASR and Qwen Omni workers. On SM90, public HTTP/SSE and the real CLI
completed ASR -> VLM with real Chinese and English recordings. The recorded run
also passed a cancel after ASR final with no VLM execution, an ASR failure with
no VLM execution, and a successful later request. Event order, parent/child
request ids, one terminal, and `in_flight=0` are in
`/tmp/umminfer-integration-logs/sm90-final/`. A later run cancelled while the
VLM was streaming and failed the ASR leg by stopping its real backend; evidence
is in `/tmp/umminfer-phase4-cancel-failure-evidence/`.

Realtime streaming added on 2026-11-13: the Qwen ASR stage requests SGLang
streaming, the realtime route forwards cumulative partials, the real client
sends PING control frames during the stream, and cancellation asks SGLang to
abort and records its `finish_reason=abort`. On 2026-11-13 the unified chat
route also passed opt-in ASR partials and a VLM-leg GPU abort; that evidence is
in `/tmp/umminfer-phase5-streaming-abort-evidence/` and [validation
5c](validation.md#5c-unified-asr-partials-and-vlm-gpu-abort).

Later runs extended this record and are documented in their single fact entries,
not restated here: scheduler-counter and GPU-hardware decode-stop evidence
reached PASS on 2026-11-14 ([validation
5e](validation.md#5e-backend-decode-stop-scheduler-sse-and-gpu-hardware-evidence));
a real decode NaN injection passed the same day ([validation
5f](validation.md#5f-real-model-compute-nan-failure-recorded-on-2026-11-14));
CUDA build, IPC, sanitizer, and stress passed on dedicated GPUs 2 and 3 (see
[SM90 status](#sm90-status)).

As of this 2026-11-13 snapshot the full Phase 3 Mac profile, weights hashes, full
resource attribution, and output reproducibility were not a complete record. The
Mac low-resource profile later passed on 2026-11-13 ([validation
5b](validation.md#5b-mac-unified-low-resource-profile)); model revisions stay
`UNKNOWN`. No full Phase 2 or Phase 3 gate claim is made.

### Phase 0 — Contract and orchestration

**Goal.** Define the worker and session contract before adding model code.
Existing chat and ASR paths keep working through it.

**Deliverables.**

- A session contract: session id, ordered turns, per-turn modality, and the
  owner of session state. The control plane owns the session; workers own model
  state only.
- A worker contract: capability declaration, input and output schema,
  streaming event types, cancel signal, backpressure signal, and terminal error
  shape. It rides on the existing MessagePack control messages; it does not add
  a second protocol stack.
- An orchestration plan: a request is a list of ordered worker steps with input
  and output binding. One step is the current chat or ASR case; several steps
  are the new case. The fixed-upstream proxy is not a plan step: it serves one
  route from one upstream and has no Coordinator, session, or orchestration.
- One event stream per request that multiplexes step events in plan order.
- Cancel, backpressure, and error propagation rules for a multi-step plan,
  including which step observes a cancel first and how a downstream step is
  informed.
- Contract tests. A two-worker plan runs with two conforming test workers, one
  of which fails; the test checks event order, cancel, error shape, and session
  isolation.

**Acceptance gate.**

| Check | Rule |
| --- | --- |
| Existing behavior | Chat JSON and chat SSE still pass the default `zig build test`, which needs `-Ddeps-prefix` and `-Dcurl-prefix`. Transcription and realtime have no C++ case in that suite; they must still pass their hand-run Python E2E: `tests/client_boundary_e2e.py` for transcription and chat boundaries, and `tests/realtime_contract_e2e.py` plus `tests/realtime_client_contract_e2e.py` for realtime, each with a real TinyCTC model. |
| Plan execution | A two-step plan with test workers returns ordered stream events and one terminal event. |
| Cancel | Cancelling a running two-step plan reaches both workers and leaves `in_flight` at zero. |
| Backpressure | A slow consumer bounds worker output without unbounded buffer growth; the test measures high-water bytes. |
| Error propagation | A failing middle step yields one terminal error with the failing step id, and later steps do not run. |
| Session isolation | Two concurrent sessions do not share turns or output events. |
| No model internals | The contract carries no model-specific field; a test worker and a real worker use the same schema. |

### Phase 1 — Real model workers

**Goal.** Replace test compute with real models behind the Phase 0 contract, one
model family per worker process.

**Deliverables.**

- An ASR worker that runs a trained model and reports real transcription, with a
  declared audio format contract and resampling at the worker boundary where the
  model needs it.
- A VLM worker that accepts text plus image input and produces text or streamed
  text. The worker declares image input in its capability record.
- Worker startup, readiness, health, and shutdown under the existing stage
  protocol.
- Model identity in every response: model id, revision, precision, and
  quantization method, so a later comparison can attribute a result.
- Per-worker resource accounting: peak accelerator memory and host RAM.

**Acceptance gate.**

| Check | Rule |
| --- | --- |
| Real ASR output | A real audio file produces text through CLI and HTTP, with model id and revision recorded, and the text is checked by a human and a reference transcript. |
| Real VLM output | A real image plus a prompt produces a decoded text answer through CLI and HTTP. HTTP 200 alone is not acceptance. |
| Streaming | Both workers stream partial output through the Phase 0 event stream. |
| Cancel | Cancel reaches both worker types and the worker process stays usable for the next request. |
| Readiness | `/ready` answers 503 before worker `stage_ready` and 200 after. |
| No simulator | No test substitutes a fake model, a handwritten response, or a generated artifact for model output. |

### Phase 2 — ASR to VLM orchestration

**Goal.** Run one request through ASR then VLM in one session, with one event
stream and one terminal result.

**Deliverables.**

- A plan that binds ASR output to VLM input.
- Ordered streaming: ASR progress and final text arrive before VLM tokens.
- Output coordination: the client receives both the transcript and the answer
  with clear step attribution.
- Error and cancel semantics for the two-step plan, including a cancel between
  steps.

**Acceptance gate.**

| Check | Rule |
| --- | --- |
| Joint output | One request with real audio and a real image returns a transcript and an answer that uses both inputs. |
| Event order | Stream events show ASR completion before the first VLM token. |
| Cancel between steps | A cancel after ASR and before VLM leaves no VLM work running and `in_flight` at zero. |
| Failure isolation | An ASR failure returns one terminal error and does not start the VLM step. |
| Session reuse | A second turn in the same session sees the first turn's transcript and answer. |

### Phase 3 — Unified multimodal end-to-end acceptance

**Goal.** Accept the unified engine through the public interfaces on real
models, on the named hardware, with the Phase 0 contract in force.

**Deliverables.**

- One acceptance script that drives the real CLI or public C++ API through a
  real server, real workers, and real models, then decodes the real artifacts.
- A recorded run: model ids and revisions, weights hashes, precision,
  quantization method, parameters, seeds, artifact SHA256, wall time, output
  length, peak accelerator memory, host RAM.
- The Mac profile and the SM90 profile, recorded separately.

**Acceptance gate.**

| Check | Rule |
| --- | --- |
| Path | CLI or public API to ummInfer server to real workers to real models to decoded artifact. A direct backend run is supporting evidence only. |
| Mac profile | Low-resource real-model run completes and its artifact decodes. |
| SM90 profile | High-precision run completes and its artifact decodes. The 2026-11-13 audio-only run is evidence for the public path, but it does not complete the full profile or its record requirements. |
| Reproducibility | The recorded parameters reproduce the recorded artifact hash, or the difference is explained. |
| Status honesty | Any unrun modality or model is recorded `BLOCKED` or `NOT_RUN`. |

The recorded-run fields and the anti-simulator rules are in
[validation section 7](validation.md#7-future-model-acceptance-gates).

### Phase 4 — Optional image and video

**Goal.** Attach image understanding, image generation, and video workers when a
use case needs them, without blocking the VLM+ASR path.

**Deliverables.**

- A capability record and a plan step per optional worker, on the same Phase 0
  contract.
- Image input to the VLM worker through the existing content part schema, and
  image output coordination when a plan produces an image artifact.
- Video as a separate worker with its own job lifecycle, if a use case requires
  local video.
- A configuration path that runs the engine with zero optional workers.

**Acceptance gate.**

| Check | Rule |
| --- | --- |
| Main path unaffected | The unified VLM+ASR plan passes its gate with every optional worker absent. |
| Image in | A real image reaches the VLM worker and the answer references its content. |
| Image out | A generated image is decoded by an image decoder; format, dimensions, color mode, and SHA256 are recorded. |
| Video | Unrun cases stay `BLOCKED` or `NOT_RUN`; no claim of local 2K or untested video output. |
| Contract reuse | Optional workers use the same event, cancel, backpressure, and error schema; no worker-specific event channel. |

**Phase 4 direct-native FLUX.2 → Wan2.2 continuity gate (Task #62,
2026-11-27).** On isolated physical GPU 1, execution commit `e5a1ed3` produced
one fixed-seed real FLUX.2 source and fed its exact PNG bytes to three native
Wan2.2 I2V runs plus three same-settings T2V controls, with only one model Stage
resident at a time. I2V first-frame/motion RGB proxies were `2.286328` /
`3.466276`; median request latency was `11,110.524 ms` versus `11,080.627 ms` for
T2V. Native anchor SHA-256 validation now rejects wrong-hash and tampered-source
inputs before generation, with deterministic binding/lifecycle/cancel/failure
coverage and independent fresh-process pixel/hash verification. The public
schema and implicit defaults are unchanged. Full public VLM narrative
orchestration, perceptual quality, and deployment remain `NOT_RUN`; exact hashes,
all per-run values, negative controls, and cleanup are in
[flux2-i2v-continuity](flux2-i2v-continuity.md).

**Phase 4 held-out temporal-selector evaluation (Task #66, 2026-11-27).** Ten new
preregistered synthetic long-video quality questions ran on sequential isolated
SM90 GPU 1 serial/batch-four stacks with 560/560 completed requests and 500/500
exact parity checks. The accepted motion-run selector's primary temporal-8 arm
matched uniform-8 at 18/60, with two improved and two worsened case/mode pairs
(`p=1.0`), so generalized improvement remains unsupported. Temporal-4 scored
30/60 versus uniform-4's 12/60 (`p=0.109375`); temporal-16 and uniform-16 both
scored 24/60. Historical Task #61 cases/scores and its Japanese miss remain
unchanged and outside the held-out denominator. Natural-video and perceptual
quality are `NOT_COVERED`/`NOT_RUN`; no runtime change followed the retained
regressions. Exact raw answers, misses, outliers, hashes, and cleanup are in
[video-temporal-heldout](video-temporal-heldout.md).

**Phase 4 natural-footage temporal-understanding gate (Task #72, 2026-11-27).**
Eight preregistered non-overlapping excerpts of the repository's existing
Apache-2.0 real-footage compilation, with eight multilingual visually grounded
questions, ran on sequential isolated SM90 GPU 1 serial/batch-four stacks. The
accepted r2 run completed 320/320 native-valid requests and 304/304 exact parity
checks. Primary temporal-8 and uniform-8 both scored 42/48 with zero improved or
worsened case/mode pairs (`p=1.0`); temporal-4 and uniform-4 both scored 48/48 as
explicit diagnostics. All 18 misses (the Italian eight-frame `Pappina` case) are
retained without new aliases, and no latency outliers occurred. Independent local
and remote processes fully decoded 165 source frames and verified RGB,
source-PTS/B-frame order, first/last anchors, temporal-2/mRoPE, all checksums, and
the unchanged Task #66 control. A timing-oracle r1 attempt is retained but
excluded. Generalized natural-video improvement and perceptual quality remain
unsupported/`NOT_RUN`; the selector and runtime are unchanged. Exact evidence is
in [video-temporal-natural](video-temporal-natural.md).

**Phase 4 real public narrative source-slot gate (Task #65, 2026-11-27).** On
isolated physical GPU 1, one real public VLM request emitted a FLUX.2 image
slot, an explicit `source=slot-0` native Wan I2V, and clean streaming speech.
The serial VLM stayed resident while FLUX, TTS, and Wan ran one output stage at
a time. The retained stream has 69 unified events, 32 complete artifacts,
source/video SHA-256 `01af1c29…150b` / `49c6ae4e…10b60`, exact binary anchor
binding, and a five-leg native/public/terminal-WAV PCM join. Frozen first-frame
and motion MAE proxies were `2.259115` / `5.124479`. Fresh remote and local
reconstruction passed, `in_flight=0`, and GPU 1 returned to 3 MiB. A raw
cancellation regression also fixed running narrative slots remaining
nonterminal; pending/running slots now both become `aborted` without changing
the public schema or implicit fallback behavior. Exact evidence and limits are
in [public-narrative-i2v](public-narrative-i2v.md). Perceptual quality,
generalization, performance baselines, and deployment remain
`NOT_RUN`/`NOT_COVERED`.

**Phase 4 real native Wan cancellation/fault-recovery gate (Task #67,
2026-11-27).** On isolated SM90 GPU 7, execution `8efa3ea` passed one valid
real-generation control, four cancellation windows (serial queued, denoise step
4/20, MP4 emission with a retained 262,192-byte partial, and post-terminal), one
native invalid-size rejection, and four following valid requests. All six valid
MP4s have SHA-256 `b1a4d7d1…7c21`; every request has one owning native terminal,
zero late public events/artifacts, and final `in_flight=0`. Raw records exposed
duplicate PUSH/PUB abort terminals; `c88e71c` adds bounded per-Stage/request
terminal deduplication and a red/green real-socket regression (6→1). Public ACK,
public terminal, native terminal, and cooperative CUDA-boundary exit are
separately timed; immediate device preemption is not claimed, and VAE-interior
cancellation remains `NOT_RUN`. Exact hashes, quantized timing intervals,
independent remote/local verification, failed attempts, and cleanup are in
[native-wan-cancel-fault](native-wan-cancel-fault.md).

**Phase 4/5 public I2V geometry and bounded latency gate (Task #74,
2026-11-27).** On isolated physical GPU 1, real public `/v1/visual/render`
FLUX.2 → native Wan I2V requests covered 704×480 wide, 480×704 tall, and
512×512→704×480 center-cover anchors. Exact public/native source binding, decoded
dimensions, one-terminal/artifact behavior, malformed-size rejection, and exact
recovery passed; first-frame/motion MAE were `1.962058/5.305492`,
`1.936932/8.516162`, and `1.886932/4.622601`. Existing geometry required no
runtime fix. The profile identified DiT as dominant (`8,811.12 ms` pooled median).
A historical preregistered pinned Batched-CFG output view showed direct CUDA
bitwise parity and exact MP4 parity across all nine baseline/candidate pairs and
the profile. Median paired public complete-artifact latency changed by
**−3.687044 ms (−0.0331393%)**; IQR was `16.829435 ms`, MAD `7.398493 ms`, six of
nine deltas were negative, and both outliers were retained. This mixed-sign,
sub-0.04% diagnostic is **NOT_PROMOTED**. Commit
`56ddc30e8079cca6924d0a3d1f9124f4f2ef0f5a` removes the candidate-only API and
default call site; the final runtime retains only geometry validation and focused
phase instrumentation, with zero candidate-related performance change. Complete
cold/warm decomposition, corrections, non-promotion rationale, and fresh
remote/local verification are in
[i2v-geometry-latency](i2v-geometry-latency.md). Perceptual quality remains
`NOT_RUN`.

**Phase 4 optional MiniMax-H3-Image external-stage contract (Task #93,
2026-11-28).** `python/umminfer_h3_image_stage.py` adds a deployment-selected
`h3_image` worker on the existing image entry and ZMQ/MessagePack contract. Its
local-only Diffusers loader rebinds modular components beneath an explicit model
root and enables automatic CPU offload. Frozen 6-step CFG-free generation,
ordered 1–16-reference editing, exact anchor/hash validation, IPC/TCP, cooperative
abort, failure recovery, one-terminal ownership, no-late-output, cleanup, and
content-addressed PNG results pass CPU/stub contract tests. Existing native
image, FLUX.2 and Wan2.2 defaults and public native orchestration are unchanged.
Real H3 loading/inference, model quality, latency, human character/style
consistency, and the paired FLUX.2-versus-H3 NS-06 gate are `NOT_RUN`; this is a
contract milestone, not an NS-06 promotion. See
[h3-image-external-stage](h3-image-external-stage.md).

### Phase 5 — Unified performance baseline and joint optimization

**Goal.** Establish one measurable baseline for the unified engine, then
optimize it without changing output.

**Deliverables.**

- A fixed configuration per path: model snapshot, prompt, `max_tokens`,
  `temperature=0`, sample count, exclusive measurement window.
- Reported metrics per path: first-event latency, total latency, output tokens
  per second, peak memory, cancellation latency, queue depth.
- Attribution per level: direct model, worker, control plane, HTTP/SSE.
- Artifact hashes and binary, stage, harness, model, and weights hashes in every
  report.

**Acceptance gate.**

| Check | Rule |
| --- | --- |
| Baseline recorded | One report per hardware profile with every path present; no skipped path. |
| Output identity | One output hash per path, equal across baseline and candidate runs. |
| No regression | Candidate first-event latency, total latency, and peak memory are not above baseline by more than 5%, or the difference is reported as unchanged. |
| Stability | The coefficient of variation is reported; `cv > 0.10` means the window was not quiet and the run repeats. |
| Attribution | The report separates model time from control-plane time. |

**Phase 5 native Qwen3-TTS continuation determinism gate (2026-11-27).** Task
#59 removed a duplicate-history read/modify/write race in the group-0
repetition-penalty CUDA kernel by deduplicating ids before one-owner logit
updates. Pristine direct-native replay reproduced generated-frame and PCM A/A
mismatches; the fixed 108-request fresh-process A/A and two native-stage runs
are byte-identical, including stream/terminal, nonstream/stream and
cancel/retry checks. Exact records are in
[realtime-first-audio](realtime-first-audio.md#task-59-native-continuation-determinism-closeout).
The full two-GPU R4 replay, fair-priority reconsideration, generalized latency
acceptance, and perceptual quality remain `NOT_RUN`/`NOT_COVERED`.

**Phase 5 native Qwen-Image-2.1 request allocator gate (Task #69,
2026-11-27).** Commit `47f8388` (rebased onto Wave 93 as `8f3dcff`) routes every direct image2 CUDA allocation/free
through the existing request-owner adapter while preserving standalone CLI,
2512, sampler, and public-schema behavior. On isolated serial SM90 GPU 1, nine
public requests passed off/on JSON/SSE and exact PNG parity, warm reuse, covered
native failure, traced denoise cancellation, recovery, and fresh-process raw
verification. Four successful covered epochs each report 607,110,944 owned
bytes peak and zero final with 299 allocations/frees; immediate public image
cancellation retains the documented missing-terminal `NOT_COVERED` boundary.
The real-CUDA fixture independently proves a nonzero 768-byte cold peak and
96-byte warm-owned peak. Exact provenance, 496 separate NVML samples, evidence
checksums, and GPU cleanup are in
[native-service.md](native-service.md#sm90-qwen-image-21-validation-gate--pass-2026-11-27).
The complete real gate was rebuilt and rerun on the Wave 93 integrated source,
preserving Task #67/#63 records and reproducing every owned-byte and media result.
Image quality, deployment, generalized performance, batching/overlap, host and
library internals remain unclaimed.

The existing MLX text-chat optimization record keeps its own convention; it is
not a unified-engine baseline. [docs/mlx.md](mlx.md) gives the
number and its conditions.

The first real SM90 unified baseline is recorded in
[performance-baseline.md](performance-baseline.md): 10 scenario blocks, 200
successful requests, and unified concurrency 1/2/4. In that pre-change baseline
one serial Omni worker delivered about 20 output tokens/s and concurrency 2/4
added queueing rather than throughput. The joint worker-concurrency change
removed the queueing ([joint-optimization.md](joint-optimization.md): at
concurrency 4 total p95 fell from 55.2 s to 14.9 s, aggregate throughput 3.6×).
A complete Phase 5 Mac unified baseline remains unmeasured; low-resource
latency and RSS are recorded in [mac-unified.md](mac-unified.md). Per-worker
model-time attribution and cancellation latency remain unmeasured.

### Phase 6 — RL rollout, trajectory, reward, and training

**Goal.** Expose the unified engine as a rollout target for reinforcement
learning, without putting training inside the serving process.

**Deliverables.**

- A rollout record per request: session id, ordered turns, per-step inputs and
  outputs, event timestamps, cancel and failure events, terminal status.
- A trajectory export in a documented format, written by the control plane, not
  by a worker.
- A reward hook at the control-plane boundary: reward is computed from recorded
  trajectories, and a trainer reads the export.
- Independent training as a separate process and repository concern. The
  serving engine does not load optimizer state.
- Determinism controls documented per worker: seed handling, sampling
  parameters, and what cannot be made deterministic.

**Acceptance gate.**

| Check | Rule |
| --- | --- |
| Export | A run produces a trajectory file that parses and contains every turn of the session. |
| Replay | Replaying a recorded trajectory reproduces the recorded outputs within the stated precision, or the difference is explained. |
| Reward boundary | Reward computation reads the export only and does not need access to worker memory. |
| Isolation | Training load does not degrade serving latency in the measured window, or the degradation is measured and reported. |
| No unverified claim | No phase claims an RL result that has not run on real models and recorded hardware. |

**Phase 6 step 2 — real optimizer-step validation (2026-11-14).** The
architecture above was exercised end to end on SM90 GPU 4 with a real 0.5B
causal LM, real GSM8K rollouts, a verifiable exact-match reward, and real
REINFORCE/AdamW updates in the separate worker process. This validates the
training architecture, not a business model-training result. The measured
evidence, scope, limits, and replay precision boundary are in
[rl-phase2](rl-phase2.md).

**Phase 6 recorded raw-SSE replay (2026-11-26).** Schema-v2 exports can now bind
normalized events to exact source-frame hashes and monotonic arrival/logical
ticks, with content-addressed raw `.sse` bytes and transport chunk/frame
boundaries outside JSONL. Deterministic CPU loopback fixtures prove
live-versus-replay byte identity, source hashes, cancellation, explicit
`source=slot-N` anchors, framing variants, and tamper rejection; schema v1 and
older v2 records remain readable. The isolated SM90 GPU 0 live gate also
passed real public text-only, interleaved visual-contract, and in-flight
cancelled captures with observed `monotonic_ns` ticks, byte-identical
fresh-process JSONL/raw/media replay, split/coalesced reads, and altered
frame/tick rejection. Visual bytes are explicitly marked contract fixtures.
This satisfies the recorded-transport replay contract only; exact hashes and
cleanup are in [sse-replay-live.md](sse-replay-live.md). Model quality,
generalized performance, and sampled token-id recovery remain unclaimed. The
phase-2 boundary-token precision limit is unchanged.

**Phase 6 real local Qwen token-export gate (2026-11-26).** The accepted strict
token-export v1 remains byte-for-byte pinned. An explicit format-v2 extension
now handles the designated `Qwen/Qwen3.8-27B` fast tokenizer's legitimate NFC
composition and byte fallback without weakening v1: exact normalized token bytes,
original UTF-8 source units, raw-offset SFT mask equivalence, complete file
hashes, and fail-closed compatibility checks. The CPU-only local-file gate passed
multilingual, emoji, combining-mark, spoken, visual-slot, explicit-anchor, and
cancelled records, plus independent fresh-process export and strong validation
with `transformers 5.6.0` / `tokenizers 0.22.2`. Exact identities, hashes, and
limitations are in [token-export-real-qwen](token-export-real-qwen.md). No GPU,
model inference, sampled decode-id recovery, serving, online rollout, or model
quality is claimed.

**Phase 6 exported-token joint-SFT gate (2026-11-26).** The bounded SFT adapter
now has an explicit `--token-source token_export` mode with strong local
v1/v2 tokenizer/file/source validation and fail-closed mixed-batch behavior;
default legacy re-encoding and no-export pack bytes are unchanged. On isolated
SM90 GPU 7, the same frozen multilingual/NFC/emoji/spoken and explicit-anchor
visual examples produced exact-equal ids, labels, masks, losses, gradients, and
updates through legacy and export-driven paths, plus byte-identical
fresh-process export checkpoint resume. Exported post-hoc ids are not sampled
online behavior ids. Commands, hashes, rejection evidence, cleanup, and scope
are in [exported-token-sft-live](exported-token-sft-live.md).

**Phase 6 exported-token joint-DPO CPU preflight gate (2026-11-26).** The DPO
adapter now has explicit `--token-source token_export` and `--preflight-only`
modes with all-or-nothing chosen/rejected v1/v2 export validation, exact shared
local tokenizer/file/runtime binding before Torch or planner output, direct
exported-target policy/reference inputs, pair/tensor/reference-bound resume
identity, and independent fresh-process bundle verification. Deterministic CPU
fixtures cover multilingual/NFC/emoji/spoken/visual/explicit-anchor pairs,
exact sigmoid/reference-mask arithmetic, invalid-input no-output/no-ML gates,
and split/resume equivalence. Legacy unexported pack bytes and the historical
real DPO evidence remain unchanged. Commands and hashes are in
[exported-token-dpo-preflight](exported-token-dpo-preflight.md). The designated
real local Qwen2.5 tokenizer gate passed two v2 preference pairs, exact
policy/reference field checks, byte-identical fresh-process reconstruction, and
five fail-closed negative cases with Torch isolated. No GPU, inference, serving,
model download, real export-driven DPO optimizer, or quality evaluation ran;
those remain `NOT_RUN`.

The Stage C joint-SFT, joint-DPO, and joint-GRPO optimizer gates are separately
bounded to deterministic schema-v2 text/visual-slot fixtures and one small local
Qwen2 model. Their commands, fail-closed input/mask contracts, checkpoint
equivalence procedures, and measured SM90 status are in
[joint-training](joint-training.md). The DPO gate records real sigmoid-DPO
policy/reference log-probabilities. The GRPO gate records complete export-bound
groups, normalized advantages, clipped policy ratios, Schulman KL, and two finite
AdamW updates on GPU 7. These architecture gates do not satisfy or substitute for
online rollout generation, model-quality, generalized-improvement, or
production-model training gates.

**Phase 6 online-rollout contract (2026-11-26).** A separate trainer-side
orchestrator defines deterministic online GRPO plans, seeds, group/candidate
order, exact request and behavior-policy/model/config/sampling hashes, required
endpoint attestation, raw-SSE/cancellation handling, bounded retry/no-retry,
complete group validation, and fresh-process byte-identical replay. Deterministic
fake-endpoint tests cover interleaved visual text and malformed/drifting groups
without ML or serving imports. The accepted frozen-offline GRPO adapter rejects
online-provenance groups. Server-side HTTP attestation (`--online-rollout-config`)
is described above. Native Qwen3.8 now provides an explicit
`behavior.logprobs=true` producer with actual sampled ids, full native
log-softmax, clean-target masks, exact loaded-tokenizer identity, and required
attestation. The isolated SM90 GPU 7 gate passed text and interleaved visual
coverage, truncation/cancellation/default-off behavior, exact fresh-process
forward recomputation (61/61 tokens, maximum absolute difference `0.0`), and
byte-identical raw replay; see
[behavior-logprobs-live](behavior-logprobs-live.md). Online optimizer execution,
batch/audio/video evidence, and model-quality outcomes remain
`NOT_RUN`/`NOT_COVERED` as applicable; see
[joint-training](joint-training.md#online-grpo-rollout-generation-and-validation-contract).

**Phase 6 first real online-rollout generation gate (2026-11-26).** The accepted
native-stage v2 identity document is written only after the real Qwen load and is
bound to its pid/start-time/executable, exact config and all 18 weight files. The
gateway independently rehashes those files and requires the same document digest
in the attached live `stage_ready` registration before consuming an attempt.
Through the actual trainer-side `umminfer_online_rollout.py` client and public
native server, a frozen ASR-free-text group and an auto-narrative interleaved-image
group each produced three fresh exposed rollouts. Two real admission-overload 503
attempts preceded six successful attempts; unique request/session/rollout ids,
export-derived rewards, raw-SSE CAS, and 17-file byte-identical fresh replay all
passed. Fresh native forwards matched all 192 sampled ids/masks with maximum
absolute logprob difference `0.0`; default, truncated, cancelled, and unsupported
responses stayed separate and `not_exposed`. Exact hashes, failed attempts,
commands, independent verification, and GPU 7 cleanup are in
[online-rollout-live](online-rollout-live.md). The visual PNG is a CPU contract
fixture. Online optimizer execution and model-quality evaluation remain `NOT_RUN`.

**Phase 6 sampled-behavior/token-export CPU alignment gate (2026-11-26).** An
independent stdlib-first validator now binds retained native sampled evidence to
trajectory token_export v1/v2 supervision ids, raw source spans, and SFT masks
before any optional tokenizer import or report output. Deterministic explicit
anchor and multilingual NFC/emoji/byte-fallback fixtures cover valid alignment
and every fail-closed mismatch class. The retained real text/visual captures
passed fresh-process strong re-encoding, all 61 sampled raw-target ids, 49
supervised masks plus 12 zero directive masks, exact raw-SSE/CAS replay, and
five tamper cases with no output. The visual clean stream legitimately
re-encodes to 24 context-dependent ids rather than the 25 masked sampled ids;
this is reported, never silently substituted. Exact hashes and future online
optimizer requirements are in
[behavior-token-alignment](behavior-token-alignment.md). New inference,
numerical logprob recomputation, online optimization, and model-quality outcomes
remain `NOT_RUN`.

**Phase 6 online-GRPO CPU preflight/run-identity gate (2026-11-26).** A separate
stdlib-first adapter now accepts only replay-validated online groups with complete
sampled behavior evidence, exact ordered rewards/advantages, fresh raw-SSE/CAS,
and independent token_export alignment when supervision is present. It binds
current/behavior/reference identities, packed ids/labels/masks, separate-reference
clipped-GRPO/Schulman-KL arithmetic fixtures, plan/group/member hashes, and every
split/checkpoint cursor into post-fix run `86a7803e675c9fa813fa1aacf18bf383e788597de61524315c1efd3a534a145c` (Task #50, pre-fix Wave 64, and fixed identities remain distinct).
Explicit `--preflight-only` and fresh-process verification produced seven
byte-identical files and rejected stale and consistently rehashed tampering with
no output or ML imports. The frozen-offline adapter and legacy pack bytes remain
unchanged. Exact source/document hashes, commands, negative gates, and future real
acceptance requirements are in
[online-grpo-preflight](online-grpo-preflight.md). Real online generation,
current/reference forwards, optimizer execution, GPU, serving, and model quality
remain `NOT_RUN`.

**Phase 6 independent online-evidence audit (2026-11-26).** A stdlib-only,
fresh-process auditor now independently reconstructs accepted plans, schedules,
requests, raw SSE/CAS, sampled ids/logprobs/masks, token-export v1/v2 source
spans, rewards/advantages, policy packing, ratio/KL fixtures, and run/checkpoint
identities without importing rollout, alignment, preflight, scoring, or objective
implementations. Retained real Task #42 text/visual captures pass structural
audit (61 sampled tokens, 49 supervised, 12 zero directive masks); deterministic
v1/v2 rollout sources, packs, run identity, and objectives rebuild byte-exactly.
The audit found a checkpoint defect: all producer cursors hashed empty
completed/remaining group-export lists because dataset `group_id` was compared to
`schedule_group_id`. A focused regression captured the failure, and commit
`ea9155d` changed only those two filters to dataset `group_id`. Before evidence
retains 16 explicit `CHECKPOINT_GROUP_EXPORT_BINDING` disagreements; fresh v1/v2
producer and independent post-fix bundles are byte-identical with zero
disagreements. Source-fingerprint/run-id changes are documented without aliasing.
Serving/trainer isolation and default legacy pack hashes pass. Exact commands,
before/after hashes, and `NOT_RUN`/unretained boundaries are in
[online-evidence-audit](online-evidence-audit.md).

**Phase 6 real-model online-GRPO preflight and sampled/logprob alignment
(2026-11-27).** The exact 18-shard Qwen3.8 model now has a real Stage C
validation gate over the retained Task #49 exposed rollouts: two complete groups
of three, v2 token exports bound to raw SSE/CAS/source spans/masks, exact native
prompt packing, and serial cold behavior/current/reference forwards on GPU 7.
All 192 sampled ids and masks (156 supervised, 36 directive-zero) passed. The
independent extended-precision FP32 log-softmax maximum difference from sampled
evidence is `2.580384863271764e-12`; current/reference differences from
independent behavior are both `0.0`. A stdlib-only fresh decimal verifier
recomputed clipped surrogate and separate-reference Schulman KL with maximum
objective difference `7.946142857142661e-17`. Four semantic tamper cases were
rejected with no report, all 112 evidence checksums passed, and GPU 7 returned
to `3 MiB`. The independent audit also gained focused retry-attempt, streaming
model-file, and Qwen EOS-key fixes without changing Task #52's sealed pre-fix
checkpoint history. Exact run/policy/process identities, tolerances, failed
pre-GPU attempts, and evidence hashes are in
[online-grpo-real-model](online-grpo-real-model.md). The final integration base
is Wave 86 `27c584e`. Real optimizer execution, exact optimizer resume/update,
new online generation, model quality, and generalized improvement remain
`NOT_RUN`; no training-quality gain is claimed.

**Phase 6 online-GRPO optimizer implementation and frozen final variance boundary
(2026-11-27).** Task #64 adds a separate pre-ML-validated, bounded Qwen3.8 LoRA
optimizer with sampled-behavior/current/reference packing, raw gradient/AdamW/
parameter-delta verification, and exact repeat/resume controls. The frozen final
R6 public plan produced six fresh attested `COVERED` rollouts and 43 supervised
sampled tokens, but only one group had nonzero variance (`[1,1,0]`, population
std `0.4714045207910317`); the other was `[0,0,0]`. The required two-group batch
therefore failed before replay/export/preflight/training. No offline continuation
or subgroup-repeat bypass is allowed. Real gradients, parameter deltas,
checkpoints, and uninterrupted/resumed second updates are **NOT_RUN**. R1–R6 and
their hashes remain negative evidence; deterministic tests and GPU 7 cleanup
pass. Exact identities and scope are in
[online-grpo-optimizer](online-grpo-optimizer.md). No quality or generalized
improvement is claimed.

**Phase 6 real online-GRPO optimizer and exact checkpoint/resume gate
(2026-11-27, Task #71).** A single preregistered R1 batch produced two complete
three-member groups, each with rewards `[1,1,0]` and population std
`0.4714045207910317`; no prompts, rewards, seeds, or memberships were changed
after observation. Six strong v2 exports, 43/43 supervised sampled tokens,
byte-identical replay, preflight reconstruction, and independent audit passed
before training. On isolated SM90 GPU 7, the exact Qwen3.8 base executed two
rank-1 FP32 LoRA AdamW updates (17,408 parameters) with real clipped-surrogate/
Schulman-KL objectives, nonzero raw gradients, moments, and parameter deltas.
Uninterrupted versus split/fresh-resumed updates, checkpoints, RNG/cursor/source
identities, references, and all raw tensors were byte-identical. The independent
stdlib verifier passed with objective maxabs `4.216757951492635e-16`; five tamper
controls rejected without reports. Two real-evidence-only fixes repaired nested
resume tensor rows and the harness's gradient-norm diagnostic matcher, each with
red/green deterministic regression evidence and no new rollout. Final run id is
`398b867627358015c903e8e42a5368bc76c21d95b358eeafea5bc7ce6cc99843`; the final
integrated base is Wave 93 `413cc9b`. Exact hashes, failed-attempt lineage, tests,
and cleanup are in [online-grpo-optimizer](online-grpo-optimizer.md). Model
quality, generalized improvement, production training, and deployment remain
`NOT_RUN`/unclaimed.

**Native public HTTP speech/PCM parity gate (2026-11-27).** Task #63 adds a
single-GPU-0 public serving gate over the accepted Task #59 TTS fix and the
Wave 91 integrated tree. Raw HTTP/SSE/JSON/direct-speech and native MessagePack
records bind each public PCM chunk and UTF-8 cursor to its actual native TTS
leg, with fresh repeats, cancellation/retry, seeded fragmentation, delayed
reads, final playback ACKs, and independent fresh-process reconstruction. The
exact direct continuation control remains separate from the VLM's retained
prose. A 29-session realtime block releases only after proving at least 4,096
native-minus-public audio events, then requires lossless drain and cleanup.
HTTP passed independently; the final no-serving-change capture released exactly
4,125−29=4,096 audio events but completed only 17 responses while 12 reset, so
full realtime parity is blocked. Commands, binary/model/config/source hashes, measured results, and evidence
checksums are in [public-speech-pcm-gate](public-speech-pcm-gate.md). Full
ASR/two-GPU R4, fair-priority, physical playback, perceptual quality, and any
latency improvement remain `NOT_RUN` or unclaimed.

**Realtime transport-validity lifecycle correction (Task #70, 2026-11-27).**
Execution commit `2b49b5b` merges official Wave 94 and separates libwebsockets idle
validity from active ASR/response ownership. The retained 5.25-minute resets are
reproduced by a deterministic 2.001-second no-PONG regression; active work now
completes with exact PCM/final ACK while the unchanged 10-second application
stall and idle-only cleanup still fire. The live verifier requires exactly 29
paused readers and exactly 4,096 audio-only pending events. Preregistration,
red/green hashes, and real GPU 0 evidence are linked from
[public-speech-pcm-gate](public-speech-pcm-gate.md). R2 completed all 29
responses with final ACKs and exact per-leg PCM joins (493 legs, 4,176 chunks,
115,034,880 bytes), while all 25 HTTP controls passed. The exact release was
4,125−29=4,096 with all readers paused. Two fresh verifier reports matched at
`cda99830…c716`; two manifest checks covered 1,266 files at `3adbd3d5…bb31`.
GPU 0 returned to 3 MiB. At that checkpoint, full R4, fair-priority, deployment,
physical playback, perceptual quality, and latency improvement remained
unclaimed or `NOT_RUN`.

**Post-determinism two-GPU R4 and first-audio gate (Task #73, 2026-11-27).**
Execution `c63d4f3f` preserves Task #59 and Task #70 and adds only serial native
TTS fair alternation under a fresh frozen contract. Four complete interleaved
runs passed all seven arms and 324 measured responses. Both A/B pairs retain
exact transcript/text/prompt/cursor/PCM identity and reduce primary median TTFA
by 46.161% and 45.921%; primary p95 falls by 60.263% and 60.048%, with serial
median changes within +0.046%/−0.011%. Same-policy A/A comparisons also have
zero PCM mismatches. The long-named alternate arm remains unchanged, native
compute overlap costs are retained, and no physical/perceptual/generalized claim
is made. Exact binaries, raw evidence hashes, paired misses, ACK-anchored virtual
playback timing, and negative attempts are in
[realtime-r4-post-determinism](realtime-r4-post-determinism.md).
The same candidate also passed the real six-session network/reconnect gate (30
server responses, nine barge-ins) and the complete public HTTP + 29/29 delayed
reader gate with exact PCM/final ACKs. HTTP, realtime parity, digital ACK timing,
physical playback, and perceptual quality remain separate claims.

**North-Star NS-01…NS-08 Before/After evaluation & engineering sprint (Tasks #75–#83, 2026-11-27/28).**
Every candidate was tested paired Before vs After directly against
[north-star-cases.md](north-star-cases.md) with zero new Stage C training:

- **Task #76 (NS-06 cross-slot visual continuity, PROMOTED):** Extended `source=slot-N` to FLUX.2 image editing (`slot-0` PNG → `slot-1` edited PNG → `slot-2` native Wan2.2 I2V) with exact binary SHA-256 verification and transitive cancellation/failure settlement. On isolated SM90 GPU 7, paired frozen NS-06 café runs improved completed keyframes/I2V previews from `1/1` to `3/3` with 2 exact image-edit links and 3 exact keyframe→I2V links ([cross-slot-visual-continuity](cross-slot-visual-continuity.md)). Human perceptual character review remains `NOT_RUN`.
- **Task #77 (NS-06/NS-08 interactive storyboard & raw replay, PROMOTED):** Zero-manual-control Web UI (Advanced collapsed by default) fixed natural 3-shot streaming preservation, directive leakage, source-bound Revise, and lossless default JSON export/import/reconnect (`14/18 → 19/19` browser checks, `2 → 0` omitted media; [storyboard-showcase](storyboard-showcase.md)). Real macOS/human NS-08 remains `NOT_RUN`.
- **Task #81 (NS-01/NS-04 Chinese Markdown & long-stream TTS lifecycle, PROMOTED_CORRECTNESS):** Strips supported Markdown presentation delimiters from native speech input while keeping public UTF-8 text/cursors intact, suppresses truncated EOF reserved directives, releases the 32-active streamed TTS slot cap on child completion, keeps independent PCM chunks outside the 60 MiB terminal aggregate cap, and preserves bounded lossless realtime slow-reader requeue. Frozen Chinese NS-01 long run moved from nonterminal 627.5 s timeout to 43/43 natural-EOS legs at 87.658 s ([ns01-tts-lifecycle](ns01-tts-lifecycle.md)); NS-01/NS-04 latency gates remain `NOT_MET`.
- **Tasks #75, #78, #79, #80, #82, #83, #86 (NS-01…NS-08 diagnostic gates, `NOT_PROMOTED`, runtime unchanged):** Preserved executable harnesses, `tools/umminfer_ns_scorecard.py`, `VideoDecodeProfile`, and compact evidence while reverting non-passing candidates:
  - **Task #75 (NS-05):** 120 s / 3,600-frame CC-BY-4.0 natural video achieved p95 first-text `1.92 s` and first-voice `2.14 s` (`< 3 s`), but exposed `0/16` model comprehension misses on default 8-frame prompts; 16-frame resize candidate had no statistically robust gain ([ns05-video-before-after](ns05-video-before-after.md)).
  - **Task #78 (NS-03):** 40-case 4-class autonomous routing baseline measured `80%` (32/40) routing accuracy and `2.5%` redundant visuals on default `main`, but exposed a first-turn `session_history` recording defect (`4/10` follow-up context); prompt candidate regressed follow-up context to `1/10` ([ns03-autonomous-routing](ns03-autonomous-routing.md)).
  - **Task #79 (NS-01/NS-02):** Automatic I2V TeaCache `0.25` cut 15-pair warm NS-02 median latency `11.04 s → 4.10 s` (`-62.8%`, all geometries `< 5 s`), but failed exact first-frame RGB parity and tall SSIM (`0.894 < 0.90`); single-GPU serial NS-01 exposed TTFA `17.4 s` / first image `7.1 s` ([ns-interactive-preview](ns-interactive-preview.md)).
  - **Task #86 (NS-02):** Boundary2 TeaCache preserved full DiT at steps 0/1/18/19 and cut 15-pair warm public median/p95 `11.187/11.299 s → 4.584/4.628 s` (`-58.9%`), with every wide/tall/square artifact `<5 s` and all cancellation/recovery controls passing. It still failed exact first-frame RGB on 15/15 pairs and tall SSIM (`0.896092 <0.90`), so candidate `b4c92ac1` was reverted by `c804a1d0`; final runtime is unchanged ([ns02-fidelity-speedup](ns02-fidelity-speedup.md)).
  - **Task #80 (NS-07/NS-08):** 30-minute 6-way mixed-modality GPU 0 soak processed 2,211–2,290 requests with 0 crashes, 0 device memory growth, and 344/344 fault recoveries, but caught 1 terminal-free timeout per arm plus a candidate timed playback-ACK mismatch; resident 5-GPU soak remains `NOT_RUN` ([ns07-ns08-readiness](ns07-ns08-readiness.md)).
  - **Tasks #82 & #83 (NS-04):** Full replay-inclusive two-interruption voice journey (`2.96 s` spoken barge-in + `400 ms` VAD silence + ASR/VLM/TTS) measured `2.879 s` baseline and `2.718 s` under 3-preview incremental early response — both above the strict `800 ms` gate ([ns04-replay-lifecycle](ns04-replay-lifecycle.md), [ns04-incremental-early-response](ns04-incremental-early-response.md)).
- **Task #85 (NS-07 30-min 6-way soak + NS-08 Web/macOS zero-control defaults, PROMOTED_ISOLATED_ENGINEERING_ONLY):** Isolated all three Task #80 soak defects to harness/verifier behavior (FIFO stage handoff, trace-rotation tracking, forwarded-native-terminal drain before TTS switch, and pre-send ACK clock ordering — zero serving C++/CUDA runtime bugs). Full 1,800-second paired 6-way soak passed both arms (`1,998 / 1,999` requests, `371/371` recoveries, `0` unexpected errors / timeouts / ACK mismatches / crashes / PCM mismatches / device growth, p95 `5,714 → 5,704 ms`) and promoted Web + macOS `ummmlx` zero-control defaults (`2 → 0` visible developer controls; [ns07-ns08-readiness](ns07-ns08-readiness.md)). Resident 5-GPU soak and real human/macOS walkthrough remain `NOT_RUN`.
- **Task #84 (NS-03/NS-08 default first-turn `session_history: true`, PROMOTED_HISTORY_FIX_ONLY):** Enabled default first-turn `session_history: true` on stateful Web and macOS clients without altering stateless API omission/server semantics. On the frozen 40-case NS-03 benchmark, follow-up context jumped from **`4/10` to `10/10`** (`2/5 → 5/5` dev, `2/5 → 5/5` held-out) with zero routing (`32/40 = 80%`) or redundancy (`1/40 = 2.5%`) regression, and passed same-process `export → clear → import → reconnect → follow-up` plus byte-exact re-export ([ns03-autonomous-routing](ns03-autonomous-routing.md), [storyboard-showcase](storyboard-showcase.md)).
- **Tasks #87, #88, #89, #90 (NS-01 / NS-02 / NS-05 diagnostic gates, `NOT_PROMOTED`, runtime restored):**
  - **Task #87 (NS-01):** Prompt candidate for streaming opening failed hard gates and was removed; baseline traces confirm clean prose starts at `0.56 s` and first TTS submit at `0.60–0.79 s`, while fallback visual waits until VLM EOF (`15.67 s`, image ready `17.16 s`; [ns01-streaming-opening](ns01-streaming-opening.md)).
  - **Task #89 (NS-02):** Fixed cuBLASLt Wan DiT candidate saved only `65.9 ms` (`11.10 s → 11.01 s`, `-0.59%`) and still broke exact bitwise RGB parity (SSIM `0.964–0.989`), proving pure cuBLASLt GEMM tuning cannot reach `< 5 s` ([ns02-exact-cuda-speedup](ns02-exact-cuda-speedup.md)).
  - **Tasks #88 & #90 (NS-05):** Duration-aware default 16-frame decoding boosted 120 s shot-change accuracy **`0/16 → 16/16`** but pushed first-voice p95 to `3.18–3.21 s > 3 s`; first-dynamic establish→animate director candidate fixed video `slot-0` self-reference into real FLUX→Wan I2V (`slot-0 → slot-1`) but regressed frozen Chinese long-form narration `43 → 24` legs — both cleanly reverted ([ns05-video-voice-cocreation](ns05-video-voice-cocreation.md), [ns05-first-video](ns05-first-video.md)).
- **Task #92 (NS-01 three-GPU parallel residency, `NOT_PROMOTED_DIAGNOSTIC`, runtime unchanged):** The frozen ASR+TTS GPU 0 / VLM GPU 1 / FLUX+Wan GPU 7 topology eliminated every measured output-stage switch and cut pooled median TTFA **`27.407 s → 0.593 s` (−97.835%)** with exact text/directives/source/per-leg PCM and about 15 s of VLM/TTS overlap. First image only moved **`17.136 s → 16.755 s` (−2.223%)**, missing the frozen 10% engineering gate; cold Chinese TTFA `885.599 ms`, all first-image, and absent-I2V hard gates remain NOT_MET. No default runtime or deployment change follows ([ns01-three-gpu-parallel](ns01-three-gpu-parallel.md)).

**Task #94 (NS-02 optional MiniMax-H3 external-stage contract, CONTRACT_ONLY).**
Added `python/umminfer_h3_video_stage.py` on the existing Python
ZeroMQ/MessagePack path with offline local-root component resolution,
`ComponentsManager` auto-offload, T2VA/I2V/FL2VA byte-and-hash binding, fixed
24 fps + 32 kHz stereo joint-output muxing, 48 MiB rejection, step/encode abort,
and IPC/TCP failure/shutdown recovery. The 19-case CPU-only stub/media suite
passed without GPU or weights. The resident Wan2.2/FLUX.2 defaults and native
runtime are unchanged. Real model execution, paired Wan/H3 speed, first-frame
RGB/SSIM, audio/perceptual quality, human review, and deployment are `NOT_RUN`;
this is not an NS-02 promotion. See
[ns02-h3-video-contract](ns02-h3-video-contract.md).

## Model support plan

These entries are not current deliverables. Their acceptance procedure,
precision rules, artifact checks, and the quantized-versus-official distinction
are in [validation section 7](validation.md#7-future-model-acceptance-gates).

| Model | Status | Target and constraints |
| --- | --- | --- |
| `Qwen3.5-Omni` | **PLANNED** | Authorized official API only. The documented model IDs are `qwen3.5-omni-plus` and `qwen3.5-omni-flash`; their documented interface accepts text, image, audio, and video input and returns text or streaming speech. Authorized access is unverified, so every execution case is `NOT_COVERED`. Do not claim image or video generation. |
| `MiniMaxAI/MiniMax-H3` | **CONTRACT_ONLY — optional external stage** | Offline T2VA/FL2VA ZMQ stage and 32 kHz/24 fps mux contracts are implemented and CPU-stub tested; real full-stack BF16 SM90 generation and paired NS-02 evaluation remain `NOT_RUN`. The open H3-Base path is limited to 768p; 2K needs hosted Context-IR/Regenerate-2K modules that are not fully open. |
| `MiniMaxAI/MiniMax-H3-Image` | **CONTRACT_IMPLEMENTED — real model NOT_RUN** | Optional local-only external stage with 6-step CFG-free generation and editing with up to 16 references. Full-stack BF16 SM90 acceptance and paired FLUX.2/NS-06 quality gate remain for a later task. |
| `thinkingmachines/Inkling-2-Mini` | **CONTRACT_IMPLEMENTED — SM90 probe in progress (W5)** | Optional `python/umminfer_inkling2_stage.py` VLM stage (`kind="inkling2"`) with transformers / loopback-openai / mlx backends, aligned to the MLX/qwen38 ZMQ+MessagePack streaming and abort contract. 32 CPU contract tests and 16 supervisor tests pass on the remote SM90 host; `zig build test` is green including `inkling2-stage-test`. The local 19.5 GB mixed NVFP4/MXFP8 checkpoint and the `transformers>=5.24` venv are validated on one free SM90 GPU (never GPUs 0/1/7); real load/first-token results are recorded in [inkling2-mini-stage.md](inkling2-mini-stage.md). Shipped config stays `vlm_stage="qwen38"`. |

The BF16 scope, the 144.05 GB / 135.38 GB disk-size figures (not VRAM), the
no-official-quantized-checkpoint rule, and the final-acceptance path all live in
[validation section 7](validation.md#7-future-model-acceptance-gates).

## Verification split

Two hardware profiles, with different jobs:

| Profile | Job | Limits |
| --- | --- | --- |
| Apple Silicon Mac | Low-consumption development. Control-plane tests, stage contract tests, small real-model chat and audio runs, CLI and client checks. | No CUDA. No H3 or H3-Image acceptance. No performance commitment. A model that cannot run inside the Mac limits stays `NOT_COVERED` on Mac. |
| NVIDIA Hopper (SM90) GPU | High-precision acceptance and quality/resource comparison. BF16 baseline, CUDA build and IPC runs, sanitizer and stress runs. | Only one owner runs builds and benchmarks at a time, in an agreed window. Do not run benchmarks concurrently with sanitizer or stress runs. |

Mac runs stay at low resource; generic MPS or offload examples do not establish
model acceptance, and a simulator never replaces the real model.

### SM90 status

**ACCESSIBLE; real Qwen worker and unified audio-only runs recorded.** The SM90
GPU container served `qwen3-asr` on GPU 1, port 31000, and `qwen3-omni`
on GPU 0, port 31001. The final path used public CLI/HTTP -> `umm-infer` ->
`UnifiedEngine` -> both external workers -> those SGLang backends. The final
snapshot used 88581 MiB on GPU 0 and 86167 MiB on GPU 1. Model revisions are
`UNKNOWN`; the Omni config declares `bfloat16`.

The 2026-11-13 evidence directory is
`/tmp/umminfer-integration-logs/sm90-final/`. It contains the topology, model
metadata, real audio hashes, transcripts, answers, event timings, Worker receive
logs, cancellation and failure checks, GPU snapshot, and `SHA256SUMS`. The run
is local evidence, not a committed result artifact. Within this audio-only
directory's scope it does not establish a full BF16 baseline. Joint image input
and same-session reuse were covered by the separate `phase4-joint` run later the
same date (see README), and the Mac low-resource profile by [validation
5b](validation.md#5b-mac-unified-low-resource-profile).

A separate window on 2026-11-14 covered the CUDA path in the same container.
It used `CUDA_VISIBLE_DEVICES=2,3`, so the SGLang workers on GPUs 0 and 1 were
not touched, and no benchmark ran at the same time. The CUDA build, IPC tests,
compute-sanitizer, and a 10/10 stress run all passed; the commands and result
table are in [validation section 8](validation.md#8-cuda-build-ipc-sanitizer-and-stress-on-sm90),
with the run record in README. The window needed two Linux build fixes (the
dependency prefix now precedes distro headers, and `src/client/openai.cpp`
names the `std::min` type). Evidence is in
`/tmp/umminfer-phase5-cuda-stress-evidence/`. CUDA relay under real model load,
zero-copy device-tensor transfer, and multi-host IPC remain `NOT_COVERED`.

A third window on 2026-11-14 covered realtime live in the same container. The
real CLI, realtime server and Qwen3-ASR stage passed incremental partials,
PING/PONG interleaving, cancel, GPU abort, and a later request. Evidence is in
`/tmp/umminfer-phase6-realtime-sm90-evidence/`; the libcurl build recipe and
result table are in [validation section 3a](validation.md#3a-sm90-realtime-live-run).

### W5 — optional Inkling-2-Mini VLM stage (2026-12-02)

`python/umminfer_inkling2_stage.py` adds an optional external VLM worker for
the Thinking Machines Lab Inkling-2-Mini checkpoint (`model_type
`inkling2_loop``, 26.4B total / ~3.4B active, looped 24-layer MoE, mixed
NVFP4/MXFP8 ~19.5 GB). It mirrors the MLX/qwen38 ZeroMQ+MessagePack VLM
contract (`stage_ready` heartbeat, `submit` with `messages` plus
`image`/`image_url`, token `stream`, terminal `complete` with
`generated_token_count`, dual-channel abort with late-frame suppression) over
IPC and TCP, with `transformers` (strict offline, TextIteratorStreamer,
single/multi-image), loopback-only `openai` SSE, and Apple-Silicon `mlx`
backends. `umminfer_service.STAGE_KINDS` gains `inkling2` as a launcher-only
optional VLM kind with a `vlm_entry_endpoint` override; the shipped config
keeps `vlm_stage="qwen38"`.

Remote SM90 gates on the shared host: `tests/inkling2_stage_test.py` 32/32
pass under `UMMINFER_STRICT_SOCKET_TESTS=1` (real IPC/TCP sockets),
`tests/umminfer_service_test.py` 16/16, and `zig build test` exits 0 with the
new `inkling2-stage-test` step (`Ran 32 tests ... OK`). The offline runner is
47 passed / 2 failed / 13 skipped; the two failures are the documented
container baseline (no node for `showcase_test` GUI cases; `ns08_zero_control`
needs the pinned git history object absent from the `.git`-excluded sync
tree), and the git-provenance files that failed in the `.git`-less tree pass
after a local `git init`. The local checkpoint download is complete. The
independent `/data01/umm-inkling2-venv` has torch 2.6.0+cu124 and reports
CUDA available on the Hopper SM90 GPU under driver 535.161.08. When the W1 resident stack
was restored on GPUs 2–6 during the window (qwen38 on GPU 3, H3 on 4/5, Wan on
6, asr/tts on 2; GPUs 0/1/7 are other tenants), the task's contingency applied:
the real single-card load and image/text first-token probe were not run against
the occupied cards; the staged probe and commands are recorded in
`/tmp/ns-seed-dev-w5-done.md` and [inkling2-mini-stage.md](inkling2-mini-stage.md).

## Next priorities

1. Record model revisions, reproducibility, and complete Phase 3 resource
   attribution. Weights hashes and HF byte-identity are already recorded in
   [performance-baseline.md](performance-baseline.md#model-snapshot-and-provenance);
   the SGLang `revision` field stays `UNKNOWN`.
2. Repeat the SM90 CUDA window under real model load, and add zero-copy
   device-tensor transfer and multi-host IPC if a use case needs them.
3. Keep the fixed-upstream proxy independent of the local unified path.
4. Track remaining engineering polish in
   [architecture.md](architecture.md#4-已知技术债与治理边界): extended visual
   evaluation before retiring fallback `native/omni` / `native/image` stages
   and external authorized `/v1/videos` upstream testing (Wave 7–8 resolved
   three-layer control-flow/stage convergence, dynamic TTS chunk metadata,
   public HTTP media passthrough, exact per-latent-frame causal streaming
   Wan2.2 3D-VAE preventing 1280x704 77-frame OOM, 7-model SHA-256 provenance
   archival, and the live 5-stage SM90 `43301` rollout).

## Explicitly unverified or unsupported

- CUDA relay under real model load, zero-copy device-tensor transfer, and
  multi-host CUDA IPC. The build, IPC tests, compute-sanitizer, and stress pass
  are recorded for SM90 on 2026-11-14.
- The full Phase 3 Mac profile and trained-ASR recognition quality. The
  low-resource Mac unified profile passed with the TinyCTC inference test model
  ([validation 5b](validation.md#5b-mac-unified-low-resource-profile)); TinyCTC
  recognition quality stays `NOT_COVERED`.
- A first-party HTTP 429 with `Retry-After` from this server.
- A successful upstream forward through the proxy. The in-tree tests prove
  configuration, route gating, and a connect failure only.
- Multi-stage dynamic batching (opt-in decode continuous batching is implemented
  for `qwen38` only; see [batching.md](batching.md)), model usage accounting,
  and per-worker queue statistics.
- Full Phase 2/3 acceptance across every modality and hardware profile.
