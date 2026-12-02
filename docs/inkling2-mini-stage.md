# Inkling-2-Mini optional external VLM stage

`python/umminfer_inkling2_stage.py` is an optional text-and-image VLM worker
for the ummInfer control plane. It speaks the same ZeroMQ + MessagePack
protocol as `python/umminfer_mlx_stage.py` and the native
`umm-native-stage-qwen38` stage. It does not replace the shipped `qwen38`
default VLM. Registration is `kind="inkling2"` in
`python/umminfer_service.py`; the shipped `service/native-service.json` keeps
`"vlm_stage": "qwen38"`.

## Model

Thinking Machines Lab `Inkling-2-Mini` (Apache-2.0). The local checkpoint used
for SM90 validation is a single-directory download with:

- `config.json`: `architectures=["Inkling2LoopForConditionalGeneration"]`,
  `model_type="inkling2_loop"`, 24 physical layers with a 3-pass loop over
  layers 6–17, 1,048,576 context, text + vision inputs.
- Quantization declared as `quantization_config.quant_method="modelopt"`,
  `quant_algo="NVFP4"` in `config.json` plus `hf_quant_config.json`; the main
  weight file is about 19.5 GB and `mtp.safetensors` about 0.64 GB.
- `chat_template.jinja`, `tokenizer.json`, `processor_config.json` and a
  `tiktoken/` directory are present.

The stage never downloads weights. The transformers backend loads the supplied
local root with `local_files_only=True` and sets `HF_HUB_OFFLINE=1` /
`TRANSFORMERS_OFFLINE=1` for the load. A root without `config.json`, or whose
`model_type` is not `inkling2_loop`, fails closed before any ML package is
imported.

## Wire protocol

Endpoints are the same three ZeroMQ sockets as the MLX stage:

| Argument | Socket | Direction |
| --- | --- | --- |
| `--recv` | PULL, bound by the stage | `submit` and channel `abort` frames from the Coordinator |
| `--coordinator` | PUSH, connected | `stage_ready`, `stream`, `complete` |
| `--abort` | SUB, connected | published `abort` frames |

Both `ipc:///absolute/path` and `tcp://host:port` endpoints are accepted by
the supervisor endpoint validator.

Frames:

- `{"type":"stage_ready","from_stage":"<name>"}` is sent once after backend
  load and repeated every 1 s as a heartbeat, so a restarted Coordinator
  re-registers the stage without restarting it.
- Submit envelope:
  `{"type":"submit","request_id":"...","data":{"request":{"inputs":{...},"params":{...}}}}`.
- `inputs.messages` is a nonempty array of `{role, content}`. `content` is a
  string or an array of parts: `{"type":"text","text":"..."}` and
  `{"type":"image"|"image_url", ...}` in OpenAI shape
  (`{"type":"image_url","image_url":{"url":"data:...|http://..."}}`) or exact
  MessagePack binary / base64 data URL under `image`.
- Convenience attachments `inputs.image`, `inputs.images`,
  `inputs.image_url`, `inputs.image_urls` are appended to the final user turn
  after images embedded in `messages`. Inline images are validated as PNG/JPEG
  and capped at 48 MiB decoded, matching the shared stage input limit.
- `params`: `max_new_tokens` (integer 1..2^31-1, default 256),
  `temperature` (finite number 0..2, default 0), `stream` (boolean, default
  false).
- Streaming emits
  `{"type":"stream","request_id":"...","from_stage":"<name>","chunk":{"text":"<delta>"}}`
  only when `params.stream` is true and the delta is non-empty.
- Terminal frame:
  `{"type":"complete","request_id":"...","from_stage":"<name>","success":true,"result":{"text":"<full>","prompt_tokens":N,"generated_token_count":N,"generated_tokens":N,"finish_reason":"stop|length"},"error":null}`.
  `generated_token_count` is the key the C++ Coordinator/HTTP usage path reads
  (`src/serve/openai_helpers.cpp`); `generated_tokens` is the task-facing alias
  for the same count. Counts are only reported when the backend observed them.
  Failure terminals use `success=false`, `result={}` and an `error` string;
  the stage stays alive and serves the next request.

Abort ownership matches the other external stages. An abort on either the SUB
channel or the PULL submit channel sets the running request's flag, removes a
queued submit, and records a 60 s tombstone for a submit that arrives later.
The single request worker checks the flag between backend events; the backend
also receives the flag for token-boundary cooperation. Frames already queued in
the control-thread outbox for an aborted request or a stopped stage are
dropped in `drain_outbox`, so no late `stream` or `complete` is forwarded.

## Backends

`--backend auto|transformers|openai|mlx` (default `auto`).

### transformers (default on Linux/SM90)

`TransformersInklingBackend` validates the checkpoint, pins `--gpu` with
`torch.cuda.set_device`, loads `AutoProcessor` and
`AutoModelForImageTextToText` (falling back to `AutoModelForCausalLM`) with
`local_files_only=True`, `torch_dtype=bfloat16` and
`device_map={"": "cuda:<gpu>"}`. The chat is rendered with the checkpoint's
own `apply_chat_template`; inline images are decoded with PIL and passed as
ordered `images`. Generation runs in a worker thread with
`TextIteratorStreamer` for true token streaming and a
`StoppingCriteria` driven by the abort flag. Token counts come from the
returned sequence length minus prompt length; `finish_reason` is `stop` on an
EOS token and `length` at the max-token cap. Requires
`transformers>=5.24` with the `inkling2_loop` architecture and a CUDA stack
compatible with the host driver; the NVFP4 `modelopt` quantization may
additionally require the `modelopt` package and matching kernels.

### openai

`OpenAICompatibleBackend` is a stdlib-only SSE adapter for a local SGLang,
vLLM or Ollama server (`--upstream-url http://127.0.0.1:8000`). It POSTs
`/chat/completions` with `stream=true` and
`stream_options.include_usage=true`, parses `data:` SSE chunks, maps delta
text, `finish_reason` and usage counts, and closes the response when the
request is aborted. The upstream host is restricted to `127.0.0.1`,
`localhost` or loopback IP literals with an explicit port; every other host is
rejected at construction so prompts and images cannot be forwarded off the
host. The HTTP opener uses an empty `ProxyHandler`, so ambient
`http_proxy`/`https_proxy` variables cannot redirect the loopback request, and
redirects are followed only when the `Location` target still passes the
loopback policy. The SSE read uses a 1 s poll timeout: an abort is observed
within about 1 s even when the upstream is silent, while `--upstream-timeout`
( default 120 s) remains the idle-read watchdog.

Usage counts are optional for this backend: a server that ignores
`stream_options.include_usage` still completes successfully with
`finish_reason` and text, and the terminal frame omits
`prompt_tokens` / `generated_token_count` (the C++ usage path treats them as
optional). Inline images are converted to base64 data URLs. Remote
`http(s)` image references in the request are rejected by default for the
openai path (the upstream server would otherwise fetch them, turning the local
stage into an SSRF pivot); pass `--allow-remote-image-urls` to forward them
verbatim. The transformers and mlx backends always require inline bytes or
data URLs.

### mlx

`MLXInklingBackend` targets Apple Silicon (32 GB+ unified memory) through
`mlx_vlm.load` / `mlx_vlm.stream_generate`, with the processor chat template
fallback. It is contract-tested with fakes only; no MLX hardware was used in
this task.

`auto` selects the openai adapter when `--upstream-url` is set, the mlx
backend on Darwin when `mlx_vlm` is importable, and the transformers backend
otherwise.

## Supervisor opt-in configuration

The default config is unchanged. To run Inkling as the VLM leg on an SM90
host, add a started launcher stage and point `vlm_stage` at its name:

```json
{
  "vlm_stage": "inkling2",
  "native_stages": [
    {"name": "qwen38", "kind": "qwen38", "model": "/opt/umminfer/models/qwen3.8-27b", "gpu": 3},
    {
      "name": "inkling2",
      "kind": "inkling2",
      "model": "/data01/models/Inkling-2-Mini",
      "gpu": 3,
      "python": "/data01/umm-inkling2-venv/bin/python",
      "launcher": "python/umminfer_inkling2_stage.py",
      "args": ["--backend", "transformers"]
    }
  ]
}
```

The optional per-stage `python` selects the independent venv that contains
`transformers>=5.24` and a CUDA build matching the host driver; without it the
supervisor uses its own interpreter, which may predate the `inkling2_loop`
architecture. `kind="inkling2"` is launcher-only: `validate_stage` rejects an
`inkling2` (like `flux2` and `h3_image`) stage that omits `launcher`, because
no `umm-native-stage-inkling2` binary exists.

The supervisor builds the server argv with
`--vlm-entry inkling2 --vlm-entry-endpoint ipc://<ipc_dir>/inkling2` and
launches the stage as
`<python> python/umminfer_inkling2_stage.py --name inkling2 --model <model>
--gpu 3 --recv ipc://<ipc_dir>/inkling2 --coordinator <completion> --abort
<abort> --backend transformers`. For a cross-container TCP VLM leg, set the
stage `recv_endpoint` to `tcp://127.0.0.1:<port>` and the top-level config
key `"vlm_entry_endpoint": "tcp://127.0.0.1:<port>"` (validated by the same
endpoint rules as `image_entry_endpoint`); the shared completion and abort
endpoints then use the matching TCP addresses. For a co-located SGLang server
use `"args": ["--backend", "openai", "--upstream-url",
"http://127.0.0.1:8000"]` and keep the stage and server on loopback.

The stage can also be run standalone for contract or live probes:

```sh
python3 python/umminfer_inkling2_stage.py \
  --name inkling2 \
  --recv ipc:///tmp/inkling2/recv \
  --coordinator ipc:///tmp/inkling2/done \
  --abort ipc:///tmp/inkling2/abort \
  --model /data01/models/Inkling-2-Mini \
  --backend transformers --gpu 3
```

## Tests

`tests/inkling2_stage_test.py` is CPU-only and runs under
`python3 -I tests/inkling2_stage_test.py`; it is registered in `build.zig` as
the `inkling2-stage-test` step and picked up by
`tools/run_offline_python_tests.py`. Coverage:

- IPC and loopback-TCP real ZeroMQ transports; `stage_ready` and the 1 s
  heartbeat; text and single/multi-image `messages` parsing (binary, data URL,
  OpenAI `image_url`, top-level attachments and ordering); streaming deltas and
  the terminal `complete` fields; non-streaming behavior.
- Abort before submit (PULL tombstone), mid-stream (SUB/PUB flag with the slow
  stub), and after completion; zero late frames at the outbox boundary; error
  terminal followed by recovery; shutdown with an active request.
- Fail-closed local config validation (missing `config.json`, wrong
  `model_type`); OpenAI loopback allowlist and real loopback SSE parsing with
  usage/finish chunks; unreachable upstream error; transformers and mlx
  backend wiring with injected fakes (event mapping, token counts, abort
  closure); backend factory selection; `umminfer_service` kind registration
  and supervisor argv discovery, plus the shipped-config default assertion.

## SM90 validation

All compile and test execution for this task ran on the remote SM90 host.
Python contract and supervisor suites and `zig build test` ran in the shared
development container at the synchronized repository tree; the model/venv
probe ran in a separate container created with `--gpus device=<one free H20>`
and a `/data01` mount, so only one physical GPU was visible inside it.
Physical GPUs 0/1/7 (other tenants) were never touched.

Contract and build gates on the final reviewed code:

- `python3 -I tests/inkling2_stage_test.py` with
  `UMMINFER_STRICT_SOCKET_TESTS=1`: **32/32 OK** in about 5.4 s. The strict
  gate turns a missing pyzmq/msgpack interpreter into an import error instead
  of a silently skipped socket suite; the remote interpreter has msgpack
  1.2.4 and pyzmq 27.1.0, so the IPC/TCP transport tests executed for real.
- `python3 -I tests/umminfer_service_test.py`: **16/16 OK**, including the new
  `test_inkling2_optional_vlm_registration` (kind registration, launcher argv,
  launcher-only rejection, `vlm_entry_endpoint` TCP override, shipped config
  unchanged).
- `/root/umm-c6rt-ckl/zig/zig build test` with the project dependency prefixes
  and `LD_LIBRARY_PATH`: **exit 0** on the final tree; the registered
  `inkling2-stage-test` step ran `Ran 32 tests in 5.366s ... OK`.
- `python3 -I tools/run_offline_python_tests.py`: **47 passed, 2 failed,
  13 skipped**. `inkling2_stage_test.py` and `umminfer_service_test.py` both
  PASS in the runner. The two file-level failures are the container
  environment baseline already recorded for earlier waves: `showcase_test.py`
  needs Node for its GUI journey cases (no Node in the container), and
  `ns08_zero_control_test.py` needs the pinned baseline git object that is
  absent from the `.git`-excluded source sync. The git-provenance test files
  that failed in the `.git`-less tree (`ns_scorecard_test`,
  `ablation_runner_test`, `controlled_measurement_test`) all pass after a
  local `git init` in the synced tree.

Model and environment facts:

- The checkpoint download completed: `model-00001-of-00001.safetensors` is
  19,526,019,168 bytes (the `.incomplete` suffix was renamed on completion)
  alongside `mtp.safetensors` (635,801,416 bytes), `config.json`,
  `hf_quant_config.json`, `chat_template.jinja`, tokenizer and processor
  files. The stage's `read_inkling_config` accepts the real root and reports
  `model_type=inkling2_loop`,
  `architectures=["Inkling2LoopForConditionalGeneration"]`, loop config
  `core_start=6, core_end=18, num_passes=3`, and
  `quantization_config={quant_method: modelopt, quant_algo: NVFP4}`.
- The host driver is 535.161.08 (CUDA 12.2 API). The task venv
  `/data01/umm-inkling2-venv` (Python 3.12) has torch 2.6.0+cu124, and
  `torch.cuda.is_available()` is True with the H20 visible inside the
  device-pinned probe container: the CUDA 12.4 wheel works on the 535 driver
  via CUDA minor-version compatibility. The shared development container's
  system Python has transformers 5.6.0, which does not contain
  `transformers.models.inkling2_loop`; `transformers>=5.24` in the task venv
  is therefore required for the real load. The package mirror's wheel
  throughput was throttled during the window, so the 5.24.1 install was still
  in progress when this document was finalized; the install command and the
  staged probe are the reproducible continuation.

Real single-card load and image/text first-token measurement were **not
executed** in this window because the restored W1 resident stack occupied
GPUs 2–6 and was healthy (`/health` ok; `asr`, `tts`, `qwen38`, `video`
supervisor children alive; the H3-Image dual-GPU container up on physical
GPUs 4/5): GPU 3 held the resident qwen38 at about 60.6 GiB, GPU 4/5 about
65/64 GiB (H3), GPU 6 about 24 GiB (Wan), GPU 2 about 11 GiB (asr/tts).
Loading the 19.5 GB Inkling checkpoint onto a shared card risked the serving
stack, which the task's GPU discipline forbids. The offline contracts and the
independent-venv compatibility probe above are the prescribed fallback.

To run the real probe in a free-GPU window, start a container pinned to one
free card with the model and venv mounted, then run the staged probe (it drives
`TransformersInklingBackend` directly on the real checkpoint: text Chinese
request plus a 256x256 red PNG request, 48 max tokens, greedy, and writes
`/data01/w5-inkling-probe.json` with load time, memory and first-token
timings):

```sh
docker run -d --name umminfer-inkling2-w5-live \
  --gpus '"device=<FREE_INDEX>"' \
  -v /data01:/data01 --shm-size=32g \
  <repo-image> sleep infinity
docker exec umminfer-inkling2-w5-live \
  /data01/umm-inkling2-venv/bin/pip install --progress-bar off \
    "transformers>=5.24.0" pillow accelerate
docker exec umminfer-inkling2-w5-live \
  /data01/umm-inkling2-venv/bin/python /data01/w5_inkling_live_probe.py
```

The probe script is staged at `/data01/w5_inkling_live_probe.py` (syntax
checked). If the ModelOpt NVFP4 path lacks Hopper kernels, the preferred
high-throughput alternative is the `openai` backend against a local SGLang or
vLLM serving the same directory with the official Inkling recipe; the stage's
SSE contract is already covered by the loopback server and process tests.

## Limits

- The transformers backend targets the upstream `inkling2_loop` implementation
  in `transformers>=5.24`; the preinstalled transformers 5.6 in the shared dev
  container does not contain the architecture, so the task venv at
  `/data01/umm-inkling2-venv` is required for the real probe.
- NVFP4 is a Blackwell-oriented format; on Hopper SM90 the `modelopt` NVFP4
  path may fall back to emulated kernels or fail to load. The openai backend
  against a native SGLang/vLLM serving the checkpoint is the preferred
  high-throughput path when the stack supports the quant config.
- The mlx backend is contract-tested only; real Apple Silicon execution is
  `NOT_RUN` in this task.
- This stage is an optional worker. No shipped config, default VLM selection,
  C++ Coordinator, or public client schema changes.
