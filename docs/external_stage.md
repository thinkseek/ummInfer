# External stage architecture

> **Current default serving path:** On GPU hosts (SM90), `umm-infer serve` now
> drives native C++/CUDA stage processes (`umm-native-stage-*`, built from
> `native/stage_cli`) over the C++ `Stage` / ZeroMQ / POSIX shared-memory
> contract. See [native/STAGE_NATIVE.md](../native/STAGE_NATIVE.md) and
> [native-service.md](native-service.md). The Python stage section below describes
> the legacy/local external Python stage path (`umminfer_mlx_stage.py`,
> `umminfer_tiny_asr_stage.py`, and optional replaceable media stages).

## External Python stage serving (local / legacy)

`umm-infer serve` without `--demo` creates a Coordinator and HTTP/WebSocket
adapters. It does not create a C++ `Stage`.

```text
CLI or public C++ API
        |
        v
HTTP(S) client -> HTTP adapter ----+
                                   |
WebSocket client -> WS adapter ----+--> Coordinator
                                          |
                                     ZeroMQ messages
                                          |
                                          v
                              external Python process
                              MLXStage or TinyASRStage
                                          |
                                          v
                                   real model forward
```

The external Python stage connects directly to the configured ZeroMQ entry,
completion, and abort endpoints. It announces `stage_ready` after loading the
model and initializing its control inputs. The Coordinator queues requests for
an unready entry stage.

The Python process owns model loading and generation. It executes one request
at a time. Abort and disconnect handling reaches MLX at token boundaries.

The external Python stage does not pass through C++ `Stage`, `SimpleScheduler`,
or C++ `CommRouter`. Its request and result data travel in ZeroMQ messages.
Python-to-C++ shared-memory `StagePayload` transfer is not implemented.

### Optional MiniMax-H3 video/audio stage

`python/umminfer_h3_video_stage.py` is a second, independent video worker on
this same external Python path. It does not replace or import the native Wan
engine and is not present in the resident deployment. A separate deployment
selects it through its video-entry and supervisor `launcher` configuration;
there is no client-side backend selector.

The process requires an explicit local Diffusers root containing
`modular_model_index.json`. It constructs `MiniMaxH3ModularPipeline` and loads
only the shared/`transformer` components used by T2VA and FL2VA with
`local_files_only=True`; component entries still naming a remote pretrained
path are overridden to the same local root. `ComponentsManager` owns automatic
CPU offload. Neither a repository id nor a URL is accepted as `--model`, and no
weight-fetch fallback exists.

Requests retain the existing video input map. `image` is the first keyframe and
`last_image` is the optional last keyframe; binary values and strict PNG/JPEG
base64 data URLs are accepted. `anchor_sha256` and `last_image_sha256`, when
present, must match those exact bytes. H3 fixes output at 24 fps with native
32 kHz stereo sound, uses aligned `17*n+5` frame counts, and rejects unsupported
guidance or wrong-modality inputs rather than dropping them. Denoising emits
existing `stream` frames with a progress chunk. A cancelled request is owned by
the Coordinator's cancelled terminal, so the worker emits no competing complete
or late artifact. Muxing never uses `-shortest`, and an MP4 above 48 MiB is an
error. The offline Before/After and NOT_RUN boundaries are recorded in
[ns02-h3-video-contract.md](ns02-h3-video-contract.md).

The real paths are in `src/main.cpp` (`run_serve`),
`src/serve/openai_api.cpp`, `src/serve/realtime_api.cpp`,
`src/pipeline/pipeline.cpp` (`Coordinator`), and
`python/umminfer_mlx_stage.py`.

## Optional FLUX.2 and MiniMax-H3-Image workers

`python/umminfer_flux2_stage.py` and `python/umminfer_h3_image_stage.py` attach
to the same configured image entry without changing the C++ Coordinator or the
public client schema. Backend selection belongs to the server configuration:
`kind="h3_image"` plus the H3 launcher selects H3 only when that deployment opts
in; existing native image and FLUX selections remain unchanged.

The H3 worker requires an existing local model root and always passes
`local_files_only=True`. It uses `MiniMaxH3ImageModularPipeline` with
`ComponentsManager.enable_auto_cpu_offload()`, freezes generation at 6 CFG-free
steps, and accepts one exact `inputs.image` or an ordered `inputs.images` array
of at most 16 references. Content hashes and explicit native anchor metadata are
validated before generation. Abort terminals remain coordinator-owned and no
late artifact is emitted after an observed abort.

Only CPU/stub contracts are implemented and tested. Real H3 inference, model
quality, latency, and paired NS-06 evaluation are `NOT_RUN`; see
[h3-image-external-stage.md](h3-image-external-stage.md).

## Optional Inkling-2-Mini VLM worker

`python/umminfer_inkling2_stage.py` is an optional text-and-image VLM stage on
the same external Python path as `umminfer_mlx_stage.py`. It speaks the exact
`stage_ready` heartbeat, `submit` / `stream` / `complete` and dual-channel
`abort` protocol over IPC or TCP, so a deployment can select it as the
`--vlm-entry` leg without changing the C++ Coordinator or the public client
schema. It is registered as `kind="inkling2"` in `umminfer_service.STAGE_KINDS`
and accepted as a `vlm_stage` kind; the shipped config still defaults to
`qwen38`.

Three backends are selectable with `--backend auto|transformers|openai|mlx`:
strict local offline `Inkling2LoopForConditionalGeneration` loading
(`model_type=inkling2_loop`, `local_files_only=True`, `TextIteratorStreamer`,
single/multi-image), a loopback-only SSE adapter for a local SGLang/vLLM/Ollama
server, and an Apple Silicon `mlx_vlm` path. The submit accepts
`inputs.messages` with text and image parts plus `inputs.image` /
`images` / `image_url` / `image_urls` convenience attachments. Abort
semantics and late-output suppression match the MLX/H3 stages. Contract
coverage and the SM90 real-model probe status are in
[inkling2-mini-stage.md](inkling2-mini-stage.md).

## C++ stage host

The separate `umm-infer stage` command and the embedded C++ API create a C++
`Stage`.

```text
Coordinator -> ZeroMQ -> C++ Stage -> SimpleScheduler -> compute function
                             |
                       next C++ Stage, if configured
```

`SimpleScheduler` belongs to the C++ `Stage` object. It executes the supplied
compute function. The current executable supplies `echo_compute`; it does not
load a production model in this path.

Between C++ stages, `Stage` uses `CommRouter` for payload transfer. The default
transport is POSIX shared memory with relay acknowledgements. Optional CUDA IPC
has its own requirements, documented in [cuda-ipc.md](cuda-ipc.md).

The C++ host path is in `src/main.cpp` (`run_stage`),
`include/umminfer/pipeline/pipeline.hpp`, `src/pipeline/pipeline.cpp`,
`src/scheduling/simple_scheduler.cpp`, and `src/comm/comm.cpp`.

## Demo mode

`serve --demo` runs one C++ `Stage` in the server process rather than an
external one. Requests still go through the Coordinator and ZeroMQ, so demo
mode tests the C++ stage host; it is not an external model server.

## HTTP and WebSocket endpoints

The HTTP adapter owns chat JSON, chat SSE, multipart transcription, health,
readiness, models, and abort. The optional realtime adapter owns the private
single-utterance WebSocket protocol. Both adapters submit requests to the same
Coordinator.

Realtime preview events are not a separate scheduler. The realtime client can
request the completed WebSocket result. Otherwise it sends retained PCM to the
HTTP transcription endpoint for the Final pass.
