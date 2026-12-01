# NS-06 MiniMax-H3-Image external-stage contract (Task #93, W1 alignment)

## Status and scope

**CONTRACT_AVAILABLE + REAL_SM90_VERIFIED (W1). NS-06 promotion and score
update: NOT_CLAIMED.** The W1 work aligns the stage to the installed
Diffusers 0.43.0 API, adds the dual-GPU resident topology, and verifies real
1024x1024 latency/memory and a five-card resident deployment on SM90. It does
not run the frozen human character/style review, a paired FLUX-vs-H3 quality
gate, or the NS-07 30-minute soak; the north-star scoreboard is unchanged.

The implementation starts from official main
`ec80318f4cf3e00461c9575c9d1f194c0e5a1833`. It adds an optional, deployment-
selected image worker; it does not replace Apache-2.0 FLUX.2-klein-4B or native
Wan2.2 defaults, add a client modality selector, alter public narrative routing,
or change the shipped `service/native-service.json`.

The Task #93 contract tests use stubs only. The W1 SM90 run used the real
`MiniMax-H3-Image` weights and the real Diffusers 0.43.0 pipeline; its
measurements are recorded below and in the W1 done report. All stub-generated
images in the unit tests remain explicitly labeled contract fixtures.

## Compact Before / After record

| Frozen NS-06-related capability | Before (`ec80318f`) | After |
| --- | --- | --- |
| H3-Image backend | **UNAVAILABLE**: model-support planning entry only; no worker or launch discovery | **CONTRACT_AVAILABLE**: `h3_image` is an optional deployment kind using the existing image entry |
| External-stage control | No H3 implementation | ZMQ + MessagePack `stage_ready`, submit, abort, shutdown, final complete and failure terminals pass on local IPC and TCP |
| Offline loading | No H3 loader | Explicit local root, `local_files_only=True`, local modular-component rebinding, and `ComponentsManager.enable_auto_cpu_offload()` verified with stubs |
| Generation settings | No H3 implementation | Exactly 6 denoising steps and neutral CFG-free `guidance_scale=1.0`; caller seed and size are preserved |
| Editing identity | Existing native FLUX path unchanged | Single `inputs.image` or ordered `inputs.images` (1–16) with exact bytes/SHA-256 identities and explicit anchor validation |
| Lifecycle | No H3 implementation | Abort-before/during/after, one owning terminal, late-output suppression, failure recovery, and shutdown cleanup pass with contract stubs |

Focused results after the W1 review-hardening follow-up:
`tests/h3_image_stage_test.py` **22/22 PASS**,
`tests/h3_video_stage_test.py` **22/22 PASS**, and
`tests/umminfer_service_test.py` **15/15 PASS**, all executed with the remote
SM90 container `python3` (the W1 directive moved all test execution off the
development Mac). The initial W1 commit ran 21/21, 21/21 and 14/14; the
follow-up added the transformer-hook abort, 5D video-array and endpoint
hardening cases. The original Task #93 run reported
`tests/h3_image_stage_test.py` **14/14 PASS**, including real local IPC and TCP
sockets with stub compute; `tests/flux2_stage_contract_test.py` **16/16 PASS**
and `tests/umminfer_service_test.py` **13/13 PASS** at that time. The approved
full `umm-test-local` suite, including the registered H3 test, also exited
**0 / PASS** in Task #93.

## Fail-closed and output contract

- Missing, null, malformed, duplicate, over-limit, wrong-modality, or wrong-hash
  references are rejected before pipeline generation. `image` and `images` are
  mutually exclusive; duplicate detection uses decoded content, not spelling.
- An explicit anchor requires a non-negative `anchor_slot_index`, exact binary or
  data-URL reference bytes, and `anchor_sha256` equal to the first reference's
  SHA-256. The existing native `source=slot-N` orchestration is unchanged.
- A success terminal carries the exact PNG bytes, byte count, decoded dimensions,
  seed, 6-step metadata, model/revision/backend, and PNG SHA-256. Empty, invalid,
  oversized, or wrong-dimension pipeline output becomes a failure terminal with
  no fabricated artifact.
- Cooperative abort polls the abort flag at each `transformer.forward` call
  (exactly one per denoise step in the Diffusers 0.43 modular H3 loop). The
  stage wraps `pipe.transformer.forward` for the duration of one request, raises
  `RequestAborted` with the current step ordinal when the flag is set, and
  restores the original forward in a `finally` block. Diffusers 0.43's H3 image
  loop exposes no step callback and does not read `pipe._interrupt`; an earlier
  callback-based hook was verified against the installed source and replaced.
  The coordinator retains ownership of the public abort terminal, as with FLUX;
  the stage emits no late success/error after an observed abort or shutdown and
  remains usable for a later request.

## Real-model boundary

The following are all **NOT_RUN**: real MiniMax-H3-Image loading or inference,
real output decoding, image quality, latency/throughput/memory, paired
FLUX.2-versus-H3 quality evaluation, cross-slot character/style consistency, and
human review. The socket and pipeline tests establish software contracts only.

A later task must obtain the approved device window and local weights, verify the
installed Diffusers API against the actual modular checkpoint, then run the real
paired FLUX.2-versus-H3 NS-06 gate. This record makes no model-improvement or
NS-06 score claim.

## W1: Diffusers 0.43.0 alignment and dual-GPU resident mode (2026-12-01)

### Verified API facts against the installed Diffusers 0.43.0

- `MiniMaxH3ImageModularPipeline.from_pretrained(...)` builds the block/spec
  graph only. Component weights load with `pipe.load_components(dtype=torch.bfloat16, local_files_only=True)`.
  The stage now calls it when present and keeps the stub-only fallback for
  pipeline doubles without the method.
- The edit workflow is selected by the singular `image` input
  (`MiniMaxH3ImageBlocks.block_trigger_inputs = ["image"]`); its type is
  `Image | list`. The plural `images` key is not a declared input and is warned
  and ignored. The stage therefore sends `image=<PIL>` for one reference and
  `image=[PIL, ...]` for an ordered list.
- With `output="images"` the real call returns the image list directly; the
  stage accepts that list, a `{"images": [...]}` map, and the stub
  `SimpleNamespace(images=[...])`.
- The joint video pipeline declares outputs `videos`, `audio` (shape
  `(1, 2, samples)`, 32 kHz) and `sampling_rate` in Diffusers 0.43.0
  (`minimax_h3/decoders.py`). The W1 fixed smoke script's `out["audios"]`
  assumption was wrong for this version: a real run printed
  `keys=['videos', 'audio', 'sampling_rate']`. The video stage requests those
  three keys and its normaliser additionally accepts the plural `audios` key,
  positional tuples and SimpleNamespace stubs.

### Dual-GPU resident mode (`--text-encoder-gpu`)

When `--text-encoder-gpu` is set and differs from `--gpu`, the stage:

1. does **not** call `ComponentsManager.enable_auto_cpu_offload()`;
2. loads all components in bf16, then pins `text_encoder` (the ~63 GB
   Qwen3-VL conditioner) to `cuda:{text_encoder_gpu}` and `transformer`
   (~62 GB) plus `vae` (~2.2 GB) to `cuda:{gpu}`;
3. wraps `text_encoder.model.forward` with a tensor device-forwarding layer so
   the encoder submodule receives its inputs on its own card;
4. reorders the pipeline's `_component_specs` map so `pipe._execution_device`
   resolves to the transformer GPU. Diffusers'
   `get_qwen3vl_prompt_embeds` creates inputs on `_execution_device`, calls
   `text_encoder.model(...)`, and moves `hidden_states[50]` back to
   `_execution_device`; the wrapper is therefore the only cross-card hop for
   the large conditioner.

Single-GPU deployments keep the previous automatic CPU-offload path unchanged.

### SM90 measurements (H20, 97 GB per card; only GPUs 2–6 used)

Before (single card, automatic CPU offload, standalone showcase, same model and
1024x1024 request): four cases took **99.8 / 107.8 / 114.9 / 106.2 s** with
peak allocated ~68–70 GB; each request paid repeated multi-tens-of-GB
CPU↔GPU component moves (the first denoise step alone was 45–52 s).

After (dual-GPU resident, physical GPU 4 = transformer+VAE as logical cuda:0,
physical GPU 5 = text encoder as logical cuda:1; stage backend probe and the
real ZMQ stage behind the supervisor agree):

| Request | Wall s | Notes | Peak VRAM (GPU4/GPU5) |
| --- | ---: | --- | --- |
| NS-01 blackhole t2i, cold (seed 45) | 14.9–15.2 | identical bytes on warm repeat | 68.8 / 66.8 GB |
| NS-01 blackhole t2i, warm | 13.7–13.9 | byte-identical to cold | 68.8 / 66.8 GB |
| NS-06 shot2 single-reference edit (seed 43) | 22.1 | real `image=<PIL>` path | 69.2 / 67.8 GB |
| NS-06 shot3 two-reference edit (seed 44) | 29.5 | real `image=[PIL,PIL]` list path | 69.5 / 68.7 GB |
| Blackhole with `min_generation_area=1024` | 3.4 | native 1024 canvas instead of the pipeline default 2048² upscale-then-downscale | 68.2 / 66.8 GB |

Load plus explicit placement took 29.2 s once. Through the deployed service
(`POST /v1/visual/render`, C++ coordinator → loopback TCP → H3 container),
seven H3 requests completed at 13.5–15.0 s for t2i and 21.0–21.9 s for
reference edits, with `in_flight` returning to 0.

### Five-card resident deployment verified

The W1 topology runs on the SM90 host using only GPUs 2–6 (GPUs 0/1/7 belong
to other tenants and were never touched): GPU 2 hosts the native ASR and TTS
stages, GPU 3 the Qwen3.8-27B VLM, GPU 4+5 the H3-Image dual-GPU stage in a
sibling container sharing the long-lived serving container's network
namespace over loopback TCP (new optional supervisor endpoints
`completion_endpoint`/`abort_endpoint`/`image_entry_endpoint` and per-stage
`recv_endpoint`; defaults remain IPC), and GPU 6 the native Wan2.2-TI2V-5B
stage. `/health` and `/ready` return 200, the bundled Web UI serves
(`<title>ummInfer</title>`, verified through an SSH tunnel), a Qwen38 chat
request returns in 0.86 s over the TCP control plane, and a Wan I2V render
returns a valid 704x480 MP4 in 5.12 s. A fixed 124-frame/5.175 s H3
video+stereo-32 kHz-audio demo also completed on GPU 6 before the redeploy.

### Boundaries retained

- The latency gain is an infrastructure/placement result. It does not meet the
  NS-01 `<2 s` first-image engineering gate by itself; that gate is owned by
  the streaming early-emission path (W2) and the visual slot still costs
  ~14 s on H3.
- Cross-shot character/style consistency was inspected on the generated
  evidence (same actor, yellow raincoat and cafe palette across the chains) but
  the frozen human blind review and the paired FLUX-vs-H3 quality gate remain
  NOT_RUN. Fixed seeds 42/43 produced a door/window scene assignment swap
  between prompt labels in the sampled chains; this is model/prompt-seed
  behaviour for the quality evaluation, not an integration defect.
- The 30-minute NS-07 mixed soak on this five-card topology is NOT_RUN.
- The full offline Python runner on the remote container reported 41 files
  passed / 6 failed / 13 skipped; the six failures are pre-existing
  environment-sensitive harness files (missing git history in the synced copy,
  Python 3.12 float repr, heavy live-harness modules) and none imports the W1
  changed modules. The three W1-targeted suites are 22/22, 22/22 and 15/15
  after the review-hardening follow-up.

### Review-hardening follow-up (2026-12-01)

An adversarial three-agent review of the W1 diff found two defects against the
installed Diffusers 0.43 source and closed both with tests:

1. **Abort hook was fictional for real 0.43.** The H3 image denoise loop
   (`minimax_h3/image/denoise.py`) has no `callback_on_step_end` parameter and
   no `_interrupt` check; unknown pipeline kwargs are warned and ignored
   (`modular_pipeline_base.py`). The stage now wraps
   `pipe.transformer.forward` per request and polls the abort flag at each of
   the six denoise steps. Tests drive the stub transformer forward per step,
   assert the underlying forward ran only for the completed steps, and assert
   hook restoration after the aborted call.
2. **Video normaliser rejected the real 5D output.**
   `VideoProcessor.postprocess_video(output_type="np")` returns
   `np.stack(frames)` with shape `(B, F, H, W, 3)`
   (`video_processor.py`). The normaliser now accepts a 5D array with batch 1,
   a 4D array, a one-video list/tuple of 4D arrays or frame lists, and rejects
   batch > 1 and unsupported types. A backend test runs the full generate →
   mux path with a 5D fake pipeline.
3. **Supervisor endpoint/argv validation tightened.** ZMQ endpoints now
   reject wildcard hosts (`0.0.0.0`, `::`, `[::]`, `*`), non-ASCII or
   non-numeric ports and out-of-range ports; endpoints are stripped and the
   normalised per-stage `recv_endpoint` is written back into the config and
   reaches the launcher argv. Stage `args` must be a list of strings. The
   pre-existing SIGHUP behaviour (server argv reload only; running stage
   children preserved) is intentional and unchanged.

The fixed image stage was redeployed to the resident dual-GPU container and
verified with a real 1024x1024 render after the follow-up commit.
