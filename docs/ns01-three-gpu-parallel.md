# NS-01 three-GPU parallel-residency diagnostic (Task #92)

## Result and promotion boundary

**NOT_PROMOTED_DIAGNOSTIC; full NS-01 remains NOT_MET.** Independent resident
stages remove the isolated serial FLUX→TTS handoff and produce a large,
repeatable TTFA and total-completion gain. They do not materially advance the
EOF-triggered fallback image, and the frozen 10% first-image engineering gate is
not met. Default serving, model, scheduler, queue, cancellation, and client
behavior is unchanged. No production rollout is authorized or claimed.

The official base is `24177a0f085a2200c329b0822a376d5974cc8220`.
The frozen parallel capture execution is
`d0b32eb7c84436d85e9c456973361549caed337d`; serial evidence-preservation
executions are `2530d713b71db4f30ffad6bcdde128ffd0363f03` and
`346ccedaeb241d220329ee74ddcd0db1be25eda2`. All arms use the exact same server,
ASR, Qwen3.8, TTS, Wan, and FLUX Stage binaries and model trees. Production
`src/`, `native/`, and `include/` have zero diff from official main.

The protocol is [preregistration.json](../benchmarks/ns01-three-gpu-parallel/preregistration.json),
and the frozen mapping is [candidate.json](../benchmarks/ns01-three-gpu-parallel/candidate.json).
No mapping changed after observing output. No prompt, model arithmetic,
TeaCache, training, optimizer, public schema, or user-facing device/routing
control changed.

## Frozen topologies and request schedule

- **Before:** all stages on physical GPU 7. VLM stays resident; FLUX stops after
  the source image, native TTS cold-starts and drains, then stops; Wan starts
  only when a video slot exists.
- **After:** ASR + native TTS on physical GPU 0, Qwen3.8 VLM on GPU 1, and
  FLUX + native Wan on GPU 7. Every stage is ready before the first request and
  remains resident across both requests. Text-only NS-01 does not execute ASR.
- Each language/topology stack is a fresh process tree. Its first public request
  is `cold-first`; the second identical request in that same stack is
  `warm-second`. Both are measured and retained—no request is discarded as an
  uncounted warmup. Chinese runs serial then parallel; English runs parallel
  then serial. Disclosed serial evidence reruns are retained separately below.
- Exact Task #87 Chinese and English requests, greedy seed 42, 768 VLM tokens,
  four-step FLUX, 29-frame/20-step Wan settings, and streaming 24 kHz mono PCM16
  are preserved. No user text contains a hand-authored visual directive or
  TeaCache option.

## Paired measurements

Values are milliseconds from public capture start. `Native PCM` is the first
read-only native TTS output tap observation; TTFA is the first public PCM
artifact. I2V is absent in every arm, so no playable or complete I2V timing is
invented.

| Case | Topology / request | First TTS submit | Native PCM | TTFA | First image | Total complete | Switches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chinese cold | serial | 797.272 | 27,748.766 | 27,749.962 | 17,292.383 | 82,620.117 | 1 |
| Chinese warm | serial | 380.380 | 27,315.908 | 27,317.201 | 16,862.898 | 82,231.014 | 1 |
| Chinese cold | parallel | 800.919 | 884.489 | 885.599 | 17,375.036 | 56,219.019 | 0 |
| Chinese warm | parallel | 381.675 | 462.323 | 463.394 | 16,126.101 | 55,773.530 | 0 |
| English cold | serial | 566.675 | 27,495.271 | 27,496.492 | 17,396.552 | 116,661.474 | 1 |
| English warm | serial | 190.924 | 27,004.277 | 27,005.606 | 16,979.361 | 116,200.822 | 1 |
| English cold | parallel | 640.125 | 722.295 | 723.429 | 17,373.920 | 90,369.906 | 0 |
| English warm | parallel | 191.848 | 268.719 | 269.877 | 16,135.920 | 89,919.586 | 0 |

Median aggregates are:

| Population / metric | Serial | Parallel | Engineering result |
| --- | ---: | ---: | --- |
| Pooled TTFA | 27,406.846 | **593.411** | **−97.835%**, every pair improves |
| Chinese TTFA | 27,533.582 | 674.496 | large repeatable handoff removal |
| English TTFA | 27,251.049 | 496.653 | large repeatable handoff removal |
| Pooled first image | 17,135.872 | 16,754.920 | **−2.223%**, below frozen 10% gate |
| Chinese total | 82,425.565 | 55,996.275 | −32.06% |
| English total | 116,431.148 | 90,144.746 | −22.58% |
| Pooled total | 99,410.469 | 73,069.302 | −26.50% |
| Pooled TTFT | 339.371 | 365.014 | both below 800 ms |

Serial VLM/TTS native-compute overlap is **0 ms in all four pairs**. Parallel
overlap is 14,751.194 / 14,786.763 ms Chinese and 14,983.667 / 15,004.329 ms
English. Overlap starts at first native PCM, not the early queued TTS submit;
using submit time would falsely claim overlap in the serial arm. Parallel TTS
also overlaps the post-EOF FLUX interval by 0.86–1.74 s. No video overlap exists
because no video slot is emitted.

## Hard thresholds

- **TTFT < 800 ms:** MET in every arm.
- **TTFA < 800 ms:** English parallel cold/warm and Chinese parallel warm pass;
  Chinese parallel cold is **885.599 ms and remains NOT_MET**. The pooled After
  median is 593.411 ms, but that does not erase the cold miss.
- **First image < 2 s:** NOT_MET in every arm (16.126–17.397 s). The model's
  fallback visual still waits for VLM EOF at about 15.2–15.7 s.
- **I2V < 5 s:** NOT_MET / NOT_RUN because no I2V slot or artifact exists.
- Human perceptual quality, physical playback, production deployment, and the
  resident five-GPU service remain NOT_RUN / NOT_CONTACTED.

## Exact content, media, and lifecycle integrity

All four Before/After pairs pass topology integrity. There are **zero
nondeterministic clean-text, semantic-directive, source, video, aggregate-PCM,
or per-leg PCM differences**.

| Frozen case | Clean text SHA-256 | Aggregate public PCM SHA-256 | Source PNG SHA-256 | Natural EOS |
| --- | --- | --- | --- | --- |
| Chinese, all four arms | `883802d889885bd032b18a3dc21c8f7e1ce77773f020ab0ee3e69a816ac8b572` | `2ce2c53454349fd70edceab97e6afe6d93cf8ffc22e7bcdf497c303222d94f78` | `f03339f84a2e6fee55fd1382335b96abf3e0aadbf158de56602240a32de48e87` | 43/43 per arm |
| English, all four arms | `14c6b62264ba535ade971aa01f50ed8911e7930b98a30aad3563031861c55690` | `aacfa3e77d79f7380c51da46c8b3224443ba9527b45ae2daad09a81a9e54eefe` | `0d341e3192272b0542224e1699f25d2e63cfa5ba3f9c502e4babbab610b2f887` | 97/97 per arm |

Every intended native TTS leg has one successful terminal and exact native
chunk order, public PCM, and terminal-WAV PCM. Every public request has one
complete terminal and one DONE, gap-free sequence, zero tag/directive leaks,
zero unowned/stale/cross-session PCM, and final `in_flight=0`.

The fallback slot's `seq/server_seq` changes from 768 to 910/911 Chinese and
895 English because parallel PCM events legitimately precede the same visual.
These four ordering shifts are retained explicitly. Slot id/index, modality,
prompt, text offset, and continuity metadata are identical; the sequence shift
is not content nondeterminism.

Both topologies retain the pre-existing ideal-content failures: no concise
opening before the fallback image, no autonomous video, and VLM `length` rather
than natural stop. The scorecard's 80 legacy failures are 10 identical
baseline/ideal failures in each of eight arms, not new After regressions.

## Source and model identities

Binary SHA-256 values are identical in every arm:

| Binary | SHA-256 |
| --- | --- |
| `umm-infer` | `9b4336af31511a7d44fb1090a946857726322458f69adef54e983b5834816a76` |
| ASR Stage | `b789461252827d29e4c6745641b821c32f7319c306702515a2b1538d0cc3964c` |
| Qwen3.8 Stage | `1eb526171686bf8c2b90d568c5de4b5eb29dbaa7f3a4a34049e56c6832fa6339` |
| TTS Stage | `ef8ee25611f540331499c371cd3538c7d777a2f24a3dc09c60bf596ddfa8422a` |
| Wan Stage | `558959692895cadeaa732e1845d99898dfc5e1facb220cc8dbd7730508b2813e` |

Model revisions remain UNKNOWN; exact tree/config identities are Qwen3.8
`22e638404d0e413007064c47d5c98ad1696a26a0e980eb2fce83cbbfcca0a304` /
`191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab`, ASR
`2b634d66b56817e11496d76402b9c282fb59235ff1a5df22a4e5e261f8bf1d06` /
`2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f`, FLUX
`10c1b2d7096cd6c2798fa9d2b9aecfab5163117cbf3d66de6f32f9a2e8f17997` /
`51a76cb1cf3ed37423a1128c79c22faee8e6fbe7f5aaeb737f0a258930dbaac0`, TTS
`69c90c52d9d88390f4b4f540b09acf40f5ead7080650585ff20d2e144aa5e69d` /
`17a07f527a1c25ea30b4e023a184482a23d3e279d697b1dc81b1bde498d29cf9`, and Wan
`b118ac07b533cf7d68a4806ec70bdf39041515673e44535afeda5cfefe761616` /
`6a72faeb564b0e894aea8fc4ef27241106eb739e8584e869b61589a65473add7`.

## Retained negative attempts and harness corrections

Seven negative trees remain external and are excluded from accepted statistics:
three Chinese pre-launch harness failures, one public-request readiness type
failure, the Chinese serial attempt whose warm TTS process overwrote the cold
EOS log, one English trace-rotation manager-timeout pair, and one English pair
cancelled before the cumulative-counter fix. Only harness defects were changed;
no request, mapping, model, or score rule was tuned on output.

Deterministic red/green coverage includes disjoint mapping, launch/readiness,
serial switches, same-request abort, per-generation log naming, trace rotation,
warm cumulative baselines, sequence-only slot shifts, exact text/PCM/anchor
identity, and missing-media/overlap behavior. The corrected shared-stack serial
manager latches `outputs_started`, drains relative to a pre-request TTS counter
baseline, retains per-generation logs, and cleans partially assigned processes.

## Adjacent controls and verification

- **NS-03 real 40-case routing/history:** independent raw verification passes
  with **32/40 = 80% routing, 1/40 = 2.5% redundant visuals, and 10/10 = 100%
  follow-up context**, exactly non-regressing the accepted current baseline;
  the 90% ideal remains NOT_MET. Development/held-out are 15/20 and 17/20.
  Twenty-seven native non-EOS legs (15 development, 12 held-out) are retained
  with exact request ids, 8,192-frame caps, PCM bytes, elapsed time, and log
  hashes; they are not rewritten as natural-EOS successes.
- **NS-06 real three-shot references and NS-08 replay:** the paired control
  independently passes `PASS_PAIRED_TECHNICAL`: Before 1/1 versus After 3/3
  keyframes/I2V, two exact image-edit links, three exact I2V links, identical
  clean prose/ASR/PCM, exact export/clear/import/re-export and real reconnect.
  The complete 275-file manifest is `b42bd403…4658d2`. The lifecycle launcher
  and actual Node 22 binary are separately hash-bound (`2438a218…c7c7` and
  `94efd062…2a90`). Both arms produce four native narration legs, so the
  preregistered three-leg target remains NOT_MET. Human character/style
  judgment remains NOT_RUN.
- **NS-04 real two-interruption journey:** ASR+TTS on GPU 0 and VLM on GPU 1.
  The complete solar → Saturn-rings → English replay passed independent raw
  WebSocket/MessagePack/history verification. First cancel was 4.522 ms and
  post-ASR first audio was 501.934 ms; replay-inclusive first audio was
  **2758.148 ms and remains NOT_MET <800 ms**. Cancel/digital-silence gates
  passed; physical microphone/speaker and perceptual listening were NOT_RUN.
- **NS-08 static lossless controls:** the production static arm independently
  verified export/import exactness, reconnect exactness, source-bound revision,
  cancellation/retry, and zero default developer controls. Chromium, real
  macOS, physical audio, and human walkthrough remain NOT_RUN.
- **Deterministic public controls:** final `umm-test-local` and ReleaseFast
  passed. Web’s full contract suite, six macOS static tests, 12 realtime
  network tests, 21 public PCM tests, and 11 raw-SSE replay tests passed.
  Native history rendering passed 2/2, remote NS-03 deterministic tests passed
  18/18 with zero skips, and the final topology suite passed 13/13.
- **Fresh native host builds:** ASR/Qwen 3/3, TTS host/config 2/2, Wan host 1/1,
  and native Stage 11/11 CTests passed. Fresh SM90 TTS determinism passed 3/3,
  all six native CUDA stages built, and all 14 Stage CTests passed, including
  TTS/ASR/image2 allocator fixtures. GPUs 0/1/7 returned to 3 MiB/0%.
- **Independent NS-01 preflight:** all eight arms and 26,495 manifest files
  verified, including seven capture-negative trees and zero nondeterministic
  content differences. Final verification reruns after every control is added.

## Verification and remaining boundaries

The machine-readable Before/After result is
[scorecard.json](../benchmarks/ns01-three-gpu-parallel/scorecard.json), SHA-256
`cd3ddbc1dee265ec659596763ef5f0f9d5729610327de85766e486c385b02a9a`. It retains
per-arm thresholds, timings, content/media outcomes, overlap, process start/stop
ticks, exact binary/model/config identities, raw hashes, negative trees, and all
control results without tracked media or per-event blobs. The complete external
self-excluded manifest has **27,340 files** and SHA-256
`4b24343b7d055626aae77f0cc7385f30cb7973ff271cc0eeed1db34836fc6ff0`.
Two fresh independent verifications are byte-identical at
`b0dbea2aa4a37cb579d8b99c715d1861d4fa417045fa125bda3cc20ad09d0804`
([tracked report](../benchmarks/ns01-three-gpu-parallel/independent-verification.json)).
They recompute raw SSE/CAS/MessagePack/WAV joins, every content/media/timing and
promotion decision, all controls, negative trees, and the complete manifest.

Parallel residency proves a real TTFA/total engineering gain, but not a first-
image or I2V solution. It therefore stays a diagnostic and does not alter the
default runtime. A future production rollout requires a separate owner-gated
evaluation, not this isolated measurement.

## Reproduction

Use exact local assets, fresh caller-selected external directories, and
explicitly idle GPUs 0, 1, and 7. No tool has an absolute output default. Start
with:

```sh
python3 -I tests/ns01_three_gpu_parallel_test.py
python3 -I tests/ns01_three_gpu_parallel_live.py --self-check
# Live: tests/ns01_three_gpu_parallel_live.py with --case/--topology, exact
# binaries/models, frozen preregistrations, and a new --out-dir.
python3 -I tests/ns01_three_gpu_parallel_scorecard.py \
  --bundle <external-bundle> --preregistration <topology-preregistration.json> \
  --golden-preregistration <golden-preregistration.json> \
  --candidate <candidate.json> --negative-root <external-bundle/negative> \
  --controls <controls.json> --out <new-scorecard.json>
python3 -I tests/ns01_three_gpu_parallel_verify.py <external-bundle> --write-manifest
python3 -I tests/ns01_three_gpu_parallel_verify.py <external-bundle> \
  --out <external-independent-report.json>
```

Raw SSE, MessagePack, media CAS, process logs, negative attempts, and complete
manifests remain external only.
