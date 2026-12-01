# NS-02 MiniMax-H3 external-stage contract record (Task #94)

## Scope and claim boundary

This is a **contract-only Before/After record**, not an NS-02 promotion and not
a Wan-versus-H3 evaluation. The native Wan2.2-TI2V-5B and FLUX.2 defaults are
unchanged. H3 is an optional server/deployment-selected external stage; clients
do not select a backend.

No GPU, real H3 weight, model download, optimizer, training run, or resident
service was used. Real H3 generation, paired Wan/H3 latency, time to first
frame, first-frame RGB parity, SSIM, perceptual video quality, audio quality,
and human review are all **NOT_RUN**. The later promotion gate still requires
the frozen paired NS-02 inputs on available devices with verified local model
revisions.

## Before / After

| Contract surface | Before: official `ec80318f4cf3` | After: this change |
| --- | --- | --- |
| External H3 executable | `python/umminfer_h3_video_stage.py` absent; no H3 stage could register | Optional `H3VideoStage` announces `stage_ready` and handles `submit`, `abort`, `shutdown`, progress `stream`, and one success/error `complete` per owned non-cancelled request |
| Transport | No H3 endpoint implementation | Existing ZMQ/MessagePack contract over both `ipc://` and `tcp://`, with ready heartbeats and abort-before-submit tombstones |
| Offline model loading | No H3 loader | Explicit local `modular_model_index.json` root only; `MiniMaxH3ModularPipeline` and every component use `local_files_only=True`, remote component paths are overridden to that root, and `ComponentsManager.enable_auto_cpu_offload` is required |
| Generation modes | H3 T2V/I2V/FL2VA unavailable | T2VA plus first-, last-, and first+last-keyframe FL2VA request/forwarding contracts; exact PNG/JPEG bytes and optional SHA-256 bindings are checked before pipeline invocation |
| Settings | No H3 validation | Fixed 24 fps, native `17*n+5` frames within the 5–15 s model envelope, 32-aligned canvas, deterministic seed, bounded steps; non-24-fps, guidance, negative-prompt, and wrong-modality inputs fail closed |
| Native soundtrack | No H3 audio path | Joint pipeline output must contain non-empty 32 kHz stereo audio with matching duration; missing, malformed, or mismatched audio is an error, never silent substitution |
| MP4 and cancellation | No H3 artifact path | H.264/AAC MP4 at 24 fps with a 1/24000 video time base and complete native audio timeline; 48 MiB overflow is rejected. Step-loop, encode, and finalize aborts produce no late artifact, and error/abort/shutdown recovery is exercised |
| Existing defaults | Native Wan and FLUX.2 active paths | Byte-for-byte untouched by this task; H3 is not present in the resident configuration |

## Offline evidence

`tests/h3_video_stage_test.py` uses stub Torch/Diffusers/pipelines and tiny
runtime-generated media. It does not claim model output. With NumPy, Pillow,
pyzmq, MessagePack, FFmpeg, and FFprobe available, all **19 tests passed**.
Coverage includes:

- offline local-root/component resolution and auto-offload arguments;
- T2V, I2V, and FL2VA conditioning, exact hash rejection, and deterministic
  generator/settings forwarding;
- IPC and TCP readiness, progress, success, validation and generation failure,
  and subsequent recovery;
- abort before submit, during a step, after generation, and after a terminal;
  clean and in-flight shutdown with no late stage-owned artifact;
- decoded H.264 frame count/order, 24 fps PTS `0,1000,...,5000`, 32 kHz stereo
  decode and sample comparison, normal AAC timeline padding accounting, MP4
  size rejection, and encode-abort cleanup;
- a regression asserting the resident Wan launcher and its 16 fps defaults are
  not replaced by H3.

Focused commands (from the repository root):

```sh
python3 -I tests/h3_video_stage_test.py
python3 -I tests/video_stage_contract_test.py
python3 -I tests/flux2_stage_contract_test.py
umm-test-local
```

The focused media/ZMQ cases skip explicitly when their third-party runtime
dependencies are unavailable; the recorded 19/19 result had all of them
installed in an isolated test environment.

## Optional deployment wiring

A separate deployment may register the stage under its chosen video entry and
use the existing supervisor `launcher` field with
`python/umminfer_h3_video_stage.py`. The launch arguments are the same external
contract endpoints as the existing Python video stage, plus the explicit local
H3 root:

```sh
python3 python/umminfer_h3_video_stage.py \
  --name video --model "$H3_MODEL_ROOT" --gpu "$H3_GPU" \
  --recv "$VIDEO_RECV_ENDPOINT" \
  --coordinator "$COMPLETION_ENDPOINT" \
  --abort "$ABORT_ENDPOINT"
```

The server-side video-entry configuration determines whether this process or
the native Wan stage receives video work. There is no manual client backend
switch. `H3_MODEL_ROOT` must already contain all required weights and
`modular_model_index.json`; the stage never downloads them. Outputs are returned
in the existing completion message. Performance logs and evaluation artifacts
are written only to caller-selected paths.
