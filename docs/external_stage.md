# External stage architecture

> **Current default serving path:** On GPU hosts (SM90), `umm-infer serve` now
> drives native C++/CUDA stage processes (`umm-native-stage-*`, built from
> `native/stage_cli`) over the C++ `Stage` / ZeroMQ / POSIX shared-memory
> contract. See [native/STAGE_NATIVE.md](../native/STAGE_NATIVE.md) and
> [native-service.md](native-service.md). The Python stage section below describes
> the legacy/local external Python stage path (`umminfer_mlx_stage.py`,
> `umminfer_tiny_asr_stage.py`).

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
