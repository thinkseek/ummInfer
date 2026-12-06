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
[feature-map.md](feature-map.md). This file holds the phases, their
gates, the model plan, and the verification split.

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

### Wave 2–5 native hardening status — 2026-11-24

The 2026-11-14 snapshot above predates the Wave 2–5 native integration work. On
the `docs/wave5-drift` line those waves are recorded in the single-source ledger
[feature-map.md](feature-map.md) (147 rows / 611 anchors against baseline
`de76e8f8`, checked by `tools/check_feature_map.py`) and in the layered status
of [model-support.md](model-support.md); stage-level detail lives in
[../native/STAGE_NATIVE.md](../native/STAGE_NATIVE.md).

- **qwen38 sampling and seed (Wave 5).** The served `umm-native-stage-qwen38`
  stage maps `temperature` / `top_p` / a signed-int64 `seed` into the engine
  sampler (`native/stage_cli/qwen38_stage.cpp`). `temperature <= 0` (or
  non-finite) stays on the exact strict argmax, i.e. bitwise greedy, and a
  fixed seed is byte-reproducible including `seed = -42`. SM90 sampling/seed
  evidence ran on GPU 0 (port 43393). The standalone
  `native/qwen38_cli` remains greedy-only; the CLI-vs-stage scope is stated in
  [../native/qwen38/README.md](../native/qwen38/README.md#known-limitations).
- **Real TTS 1.7B and ASR 1.7B (Wave 5).** The config-driven CustomVoice
  0.6B/1.7B TTS stage serves `/v1/audio/speech` with real-weight SM90 evidence
  on GPU 7 (port 43395); the sharded Qwen3-ASR-1.7B checkpoint serves
  `/v1/audio/transcriptions` on GPU 1 (port 43392). ASR / Omni / TTS remain
  greedy decoders.
- **Native Wan2.2 video (Wave 5).** A sixth native binary,
  `umm-native-stage-video`, links the full UMT5 / DiT (M3 CUDA backbone) / VAE
  pipeline and passed stage-level real-weight E2E on GPU 6 (352×256 9-frame
  H.264 MP4). It is intentionally absent from `service/native-service.json`,
  which keeps the five resident accepted stages.
- **GPU-free host CTest suites present.** `native/{omni,image,image2,qwen38,tts,video}_tests`
  and `native/umm_asr_native/` each carry a GPU-free `test_host.cpp` wired into
  the respective CMake/CTest target. The 2026-11-23 `f29d05e` host-coverage
  pass restored/expanded the omni/image2/tts/ASR/stage-common suites after the
  `ab51cf5` removal; the qwen38 host suite (sampling/prefix reuse) and the video
  host tests ship with their Wave 5 slices, and `native/image_tests` dates to
  the initial tree. The older GPU golden/evidence scaffolding and
  `native/stage_tests/` remain deleted; the engine docs now mark the retired GPU
  suites as historical.
- **Still `NOT_RUN`.** The resident `43301` supervisor redeploy onto the
  Waves 1–5 topology, the end-to-end `UnifiedEngine` video acceptance gate
  (HTTP/SSE + MP4 reassembly), and the externally authorized `/v1/videos`
  upstream test have not run. Deterministic contract and host-CTest passes do
  not substitute for those gates.

The Phase 0–6 plan below is unchanged; Waves 2–5 are the native executor and
real-evidence wave that advances Phases 1–4 rather than adding a new phase.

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

## Model support plan

These entries are not current deliverables. Their acceptance procedure,
precision rules, artifact checks, and the quantized-versus-official distinction
are in [validation section 7](validation.md#7-future-model-acceptance-gates).

| Model | Status | Target and constraints |
| --- | --- | --- |
| `Qwen3.5-Omni` | **PLANNED** | Authorized official API only. The documented model IDs are `qwen3.5-omni-plus` and `qwen3.5-omni-flash`; their documented interface accepts text, image, audio, and video input and returns text or streaming speech. Authorized access is unverified, so every execution case is `NOT_COVERED`. Do not claim image or video generation. |
| `MiniMaxAI/MiniMax-H3` | **IN_PROGRESS — integration planning** | Full-stack BF16 baseline on SM90. The open H3-Base path is limited to 768p; 2K needs hosted Context-IR/Regenerate-2K modules that are not fully open. |
| `MiniMaxAI/MiniMax-H3-Image` | **IN_PROGRESS — integration planning** | Full-stack BF16 baseline on SM90. Text-to-image and editing with up to 16 reference images. |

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

## Next priorities

1. Record model revisions, reproducibility, and complete Phase 3 resource
   attribution. Weights hashes and HF byte-identity are already recorded in
   [performance-baseline.md](performance-baseline.md#model-snapshot-and-provenance);
   the SGLang `revision` field stays `UNKNOWN`.
2. Repeat the SM90 CUDA window under real model load, and add zero-copy
   device-tensor transfer and multi-host IPC if a use case needs them.
3. Keep the fixed-upstream proxy independent of the local unified path.
4. Resolve remaining control-plane technical debt tracked in
   [architecture.md](architecture.md#4-已知技术债与治理边界): replace the
   `http-` prefix check in `RealtimeApi::drain_unified` with explicit ownership,
   align HTTP-vs-`unified_schema` validation rules, and expand unit coverage for
   `SimpleScheduler`, streamed TTS limits, and `cancel_for_session`.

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
