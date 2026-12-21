# ummmlx

A native macOS SwiftUI desktop client for **ummInfer Sky Live** (full-duplex screen control, voice steering, and realtime visual memory) and the OpenAI-compatible unified server. Zero third-party runtime dependencies.

## Sky Live (Default Zero-Config Mode)

Launching `ummmlx.app` enters Sky Live mode directly with all optimal engine features active by default:

- **Automatic gateway discovery**: Connects to the configured endpoint (default `http://127.0.0.1:43500/v1`, or any production `https://host/v1` over port `443`) and falls back across healthy local ports (`43500`, `43510`, `30002`, `8080`) automatically.
- **Single-pass fused vision + cancellable async tools**: `fuse_frame_query=true`, `async_tools=true`, `action_preemption=true`, `action_ttl_ms=4000`, and `skill_profile="workspace"` are enabled out of the box with zero manual tuning.
- **Full-duplex voice & one-click mic mute (`⌘⇧M`)**: Continuous 16 kHz mono PCM16 streaming via `AVCaptureSession` (works across USB/wireless/built-in mics), instant voice stop, optional opt-in 5 s CAM++ personal voiceprint lock, and a top-bar mute button that silences the mic without dropping screen monitoring.
- **Pinned clickable permissions & local safety**: Missing macOS Screen Recording or Accessibility permissions stay pinned directly under the top bar (and in Settings) with one-click deep links into System Settings and **重启生效** relaunch. High-risk desktop actions always pause for a local **Guardian** approval card; moving the physical mouse/keyboard or pressing `Esc` twice yields control immediately.
- **Minimal Settings sheet**: Daily controls (connection status + reconnect, clickable system permissions, mic selector, appearance, clear history) stay front and center, while developer knobs (`Base URL`, `Model`, `skill_profile`, multi-GPU interleaving, preview overlay) stay collapsed inside a fixed-size `.sheet`.

## Legacy Chat & Multimodal Features (`--automation`)

- Text chat over `POST /chat/completions` with incremental SSE output.
- Parsed `unified` events: `asr_final`, `vlm_delta`, `artifact`, `leg_error`,
  `complete`, `error`, `cancelled`.
- Strict `unified.seq`: must start at 0 and advance by 1. A gap or repeat fails
  the request; the client never continues silently.
- Generated PNG/JPEG artifacts show as thumbnails; click opens the full image.
- Audio turns enable `audio.stream: true`, schedule verified `audio/pcm`
  (PCM16) chunks onto `AVAudioPlayerNode` as they arrive, and coalesce the turn
  into one inline WAV card with Play, Stop, and duration for replay. Image +
  audio multimodal turns continue to accept whole `audio/wav` artifacts.
- Artifact chunks are merged by `artifact_id`, then checked against the final
  chunk's `bytes` and `sha256`. A mismatch fails the request.
- Local voice input with Apple's on-device speech model: microphone and audio
  file, partial transcript while recording, editable text on completion.
- The server session id is remembered and the first eight characters are shown.
- Multi-turn history: the client replays complete exchanges. When a unified
  server rejects replayed text ("at most one text part"), it retries once with
  the last user message plus `session_history: true`.
- Native video input uses bounded Uniform sampling by default. Advanced > Input
  frames > Temporal opts into motion/scene keyframe selection with validated
  thresholds, independently of generated-video Fast Video.
- Fresh chats automatically route narrative output across text, image, audio,
  and video with streaming voice, three slots, 512 tokens, and I2V continuity.
  No modality, sampling, frame-budget, voice-output, or echo tuning is required;
  those developer controls live only behind the collapsed **Advanced** UI.
- Light, dark, and system appearance.

## Native video input

Attach an MP4, WebM, or QuickTime video with **+ Vid**. Image and video inputs
remain mutually exclusive and video uploads retain the 32 MiB limit. The default
**Input frames: Uniform** and **Budget: Default (8, omitted)** settings omit
`video_url.frame_selection`, so existing request bodies are unchanged.
**Temporal** enables Motion and Scene fields and sends numeric
`motion_threshold`/`scene_threshold` values. Both are required, finite, and in
`[0,1]`; invalid input is reported before any request and does not discard the
attachment.

Explicit **4**, **8**, or **16** emits exactly that integer as
`frame_selection.max_frames` under either policy. Uniform+budget sends only
`policy`/`max_frames`; Temporal+budget retains both thresholds. Explicit 8 is
not the same wire form as omission. The budget labels describe lower/higher
selection, prefill, and ViT cost, not an answer-quality guarantee. New chats and
preset changes restore the default controls; reconnects validate fresh current
values.

JSON session exports include optional root `video_frame_selection` only when
non-default. All six Uniform/Temporal 4/8/16 forms survive export, import, and
re-export. Missing fields reset to defaults, while strings, booleans, floats,
unsupported integers, and unknown fields reject the import without changing the
existing conversation or controls.

Input selection is unrelated to generated-video **Fast Video**, which continues
to send only `video.teacache_thresh: 0.05` when enabled. Existing frames, steps,
CFG, model, narrative, and realtime settings are independent. Swift tests cover
default omission, exact opt-in serialization, inclusive 0/1 bounds, invalid
input, reset/reconnect, rejected-import immutability, and session round trips.
Physical macOS UI validation, Swift execution on this Linux host, and real
video-quality/latency runs are `NOT_RUN`.

## Local speech input

Both paths use `SFSpeechRecognizer` with `requiresOnDeviceRecognition = true`:

- microphone: `SFSpeechAudioBufferRecognitionRequest` + `AVAudioEngine`;
- audio file: `SFSpeechURLRecognitionRequest`.

Audio, partial transcripts, and the recognition request never leave this Mac
and are never sent to an umm server. The UI states this next to the composer.

Requirements:

- The app bundle must carry `NSMicrophoneUsageDescription` and
  `NSSpeechRecognitionUsageDescription` (`Support/Info.plist`).
- Dictation must be enabled in System Settings > Keyboard > Dictation. Without
  it, macOS returns "Siri and Dictation are disabled".
- The first microphone or file run asks for Speech Recognition permission;
  microphone input also asks for Microphone permission.
- `Scripts/build.sh` automatically signs the bundle with a persistent certificate
  when present in the login keychain (e.g. `"ummmlx Dev"` or `UMMMLX_SIGN_IDENTITY`),
  falling back to ad-hoc signing only if no persistent identity exists. Using a
  persistent certificate binds macOS TCC grants to the certificate root rather than
  per-build `cdhash`, so rebuilds never invalidate Screen Recording or Accessibility permissions.

The recognizer is behind `protocol SpeechTranscribing`; unit tests use a fake
and need neither a microphone nor permissions. The default language is en-US.

## Endpoint policy

`https` is accepted for any host. Plain `http` is accepted only for:

- loopback (`127.0.0.0/8`, `::1`, `localhost`);
- private literal addresses (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`,
  IPv6 `fc00::/7`);
- hosts listed in `UMMMLX_HTTP_HOSTS` (comma-separated).

Credentials in the URL, a query, a fragment, and redirects are rejected.
A private literal such as `http://<container-ip>:43301/v1` (in RFC 1918
`172.16.0.0/12`) is accepted. When a Mac cannot reach the container bridge
directly, forward it over SSH (substituting your real `<container-ip>` and
`<gpu-host>`) and point the app at loopback:

```sh
/usr/bin/ssh -N -L 43301:<container-ip>:43301 <gpu-host>
# then use http://127.0.0.1:43301/v1 in the app
```

## Limits

- One SSE line: 4 MiB; one SSE event: 4 MiB; a stream: 64 MiB.
- A request must end with `data: [DONE]`; a truncated stream is an error.
- Per artifact: 48 MiB decoded (image and audio); per request: 60 MiB decoded.
- The client timeout is 600 s per request and 900 s per resource. Image
  generation measured about 225 s on the NVIDIA Hopper (SM90) native chain.

## Build, sign, and install

```sh
cd clients/ummmlx
swift test
Scripts/build.sh release --install
open -a /Applications/ummmlx.app
```

`Scripts/build.sh release --install` builds the Release bundle, signs it with the
persistent `"ummmlx Dev"` certificate (or `UMMMLX_SIGN_IDENTITY` if set), copies it
to `/Applications/ummmlx.app` via `ditto` without stripping the signature, and verifies
the designated requirement so macOS TCC permissions survive future upgrades.
See [docs/production-deployment.md](../../docs/production-deployment.md) for single-domain
`https://` + `wss://` (`:443`) deployment.

## Automation

Static capture (no server contact, no persisted preferences):

```sh
build/ummmlx.app/Contents/MacOS/ummmlx --automation \
  --output=/tmp/ummmlx-static.json --screenshots=/tmp/ummmlx-static
```

Text conversation, Stop, same-session second turn, and a visible server error:

```sh
build/ummmlx.app/Contents/MacOS/ummmlx --automation --stop-first \
  --endpoint=http://127.0.0.1:43301/v1 --model=qwen3-native \
  --prompt="Reply with one short sentence." \
  --followup-prompt="Reply with one short sentence about the previous reply." \
  --error-model=qwen3-native-not-served \
  --output=/tmp/ummmlx-text.json --screenshots=/tmp/ummmlx-text
```

One multimodal request (text + image + audio), then light and dark screenshots:

```sh
build/ummmlx.app/Contents/MacOS/ummmlx --automation --multimodal \
  --endpoint=http://127.0.0.1:43301/v1 --model=qwen3-native \
  --prompt="PROMPT_REDACTED" --image-size=512x512 --voice=vivian \
  --output=/tmp/ummmlx-multimodal.json --screenshots=/tmp/ummmlx-multimodal
```

Local file recognition through `SFSpeechURLRecognitionRequest`:

```sh
build/ummmlx.app/Contents/MacOS/ummmlx --automation \
  --asr-file=/path/to/16k-mono.wav \
  --output=/tmp/ummmlx-asr.json --screenshots=/tmp/ummmlx-asr
```

Every run writes `automation.json`. Report values include `asr_text`,
`asr_on_device`, `artifacts` (id, MIME type, byte count, SHA256, never bytes),
and `session_id`. The report never carries prompt text, audio bytes, or base64.
Screenshots are window captures and show the conversation, so pass
`--prompt=PROMPT_REDACTED` when the screenshots are shared as evidence.

`Scripts/real_e2e.py` remains the frozen local MLX gate. It starts an exclusive
server and stage, drives the GUI, and checks request history, Stop, and a real
400. It needs `UMMMLX_SERVER` (the frozen binary) and `UMMMLX_MODEL`.

### Fault regression (no server)

`--automation --faults` drives the real `ChatModel`, `ChatClient`, `URLSession`
and `LiveAudioStreamPlayer` through a scripted transport inside the app. It
opens no socket, needs no ummInfer server, and asks for no microphone
permission:

```sh
build/ummmlx.app/Contents/MacOS/ummmlx --automation --faults \
  --output=/tmp/ummmlx-faults.json
```

It exits 0 only when every check passes and writes the same checks to
`--output`.

| Check | Path |
| --- | --- |
| `audio_cancel`, `audio_cancel_next_request` | Stop during streamed PCM, then a clean request in the same chat |
| `network_drop_visible`, `network_drop_recovery` | Connection lost after a delta, then a successful request |
| `server_error_visible`, `server_error_recovery` | HTTP 503, then a successful request |
| `asr_failure_visible` | Speech permission denied |
| `asr_ends_without_final` | Recognition ends without a final result |
| `jitter_burst`, `jitter_slow`, `jitter_reset` | Burst delivery, a 2.5 s gap, and the stream after a slow one |

The plain `--automation` runs above remain the live-server GUI gate; they are
the only path that contacts a server. The fault gate is the unattended
regression for the failure paths that the live gate cannot inject. `swift test`
covers the same fault paths without the GUI, plus the parser and artifact
checks.

## Voxt reuse

Voxt commit `5645daf0480e9bf572b45a2bba8b8e2f1e642daa` supplied the SSE/error
handling structure and the neutral/teal design tokens. Modified Swift ports and
unmodified reference sources are identified in `ThirdParty/README.md`. Apache
license and NOTICE files are retained.

## NOT_COVERED

- Tools.
- Physical platform UI checks and real-model video temporal quality/latency.
- Model downloads, accounts, cloud provider presets, and HTTPS E2E.
- Persistent history across launches, multiple saved sessions, and retries.
- Immediate cancellation inside a model call on the server.
- Code signing with a certificate, notarization, sandboxing, installer, DMG.
