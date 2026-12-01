# NS-06 MiniMax-H3-Image external-stage contract (Task #93)

## Status and scope

**CONTRACT_AVAILABLE / CPU_ONLY. NS-06 promotion and score update: NOT_RUN.**
The implementation starts from official main
`ec80318f4cf3e00461c9575c9d1f194c0e5a1833`. It adds an optional, deployment-
selected image worker; it does not replace Apache-2.0 FLUX.2-klein-4B or native
Wan2.2 defaults, add a client modality selector, alter public narrative routing,
or change the resident service configuration.

No GPU, real H3 weights, model download, optimizer, training run, or resident
service was used. All generated images in the tests are explicitly labeled
contract fixtures from a stub backend.

## Compact Before / After record

| Frozen NS-06-related capability | Before (`ec80318f`) | After |
| --- | --- | --- |
| H3-Image backend | **UNAVAILABLE**: model-support planning entry only; no worker or launch discovery | **CONTRACT_AVAILABLE**: `h3_image` is an optional deployment kind using the existing image entry |
| External-stage control | No H3 implementation | ZMQ + MessagePack `stage_ready`, submit, abort, shutdown, final complete and failure terminals pass on local IPC and TCP |
| Offline loading | No H3 loader | Explicit local root, `local_files_only=True`, local modular-component rebinding, and `ComponentsManager.enable_auto_cpu_offload()` verified with stubs |
| Generation settings | No H3 implementation | Exactly 6 denoising steps and neutral CFG-free `guidance_scale=1.0`; caller seed and size are preserved |
| Editing identity | Existing native FLUX path unchanged | Single `inputs.image` or ordered `inputs.images` (1–16) with exact bytes/SHA-256 identities and explicit anchor validation |
| Lifecycle | No H3 implementation | Abort-before/during/after, one owning terminal, late-output suppression, failure recovery, and shutdown cleanup pass with contract stubs |

Focused results: `tests/h3_image_stage_test.py` **14/14 PASS**, including real
local IPC and TCP sockets with stub compute; existing
`tests/flux2_stage_contract_test.py` **16/16 PASS** and
`tests/umminfer_service_test.py` **13/13 PASS**. The approved full
`umm-test-local` suite, including the registered H3 test, also exited **0 / PASS**.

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
- Step callbacks cooperatively interrupt Diffusers. The coordinator retains
  ownership of the public abort terminal, as with FLUX; the stage emits no late
  success/error after an observed abort or shutdown and remains usable for a
  later request.

## Real-model boundary

The following are all **NOT_RUN**: real MiniMax-H3-Image loading or inference,
real output decoding, image quality, latency/throughput/memory, paired
FLUX.2-versus-H3 quality evaluation, cross-slot character/style consistency, and
human review. The socket and pipeline tests establish software contracts only.

A later task must obtain the approved device window and local weights, verify the
installed Diffusers API against the actual modular checkpoint, then run the real
paired FLUX.2-versus-H3 NS-06 gate. This record makes no model-improvement or
NS-06 score claim.
