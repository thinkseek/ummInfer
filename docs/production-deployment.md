# Production Deployment Guide

This guide describes the recommended production architecture for running **ummInfer** reliably without manual SSH tunnels, ad-hoc port forwarding, or Python inference overhead.

---

## 1. Three-Layer Production Architecture

```mermaid
flowchart LR
  subgraph Client["Thin Client & Local Safety Sandbox"]
    MAC["macOS App (ummmlx)<br/>30 FPS Incremental Capture · CGEvent<br/>Guardian Approvals · Human Interrupt"]
    WEB["Browser Studio (live.html)<br/>WebAudio · getDisplayMedia · Guardian"]
  end

  subgraph Edge["Edge Gateway (:443 TLS)"]
    PROXY["Caddy / Nginx / Envoy<br/>HTTPS + WSS Single Domain<br/>Bearer Auth · Session-Sticky Routing"]
  end

  subgraph Node["GPU Inference Node (100% Pure C++/CUDA, systemd)"]
    GW["umm-infer serve (C++20)<br/>HTTP :43500 · WS :43501"]
    ASR["umm-native-stage-asr<br/>FireRedASR2-LLM"]
    ATD["umm-native-stage-atd<br/>GTCRN + CAM++ + Turn Detection"]
    VLM["VLM Brain Pool<br/>DeepSeek-V4.1 (TP=4) / 1–3× Inkling-2-Mini"]
  end

  MAC -- "https:// + wss:// :443" --> PROXY
  WEB -- "https:// + wss:// :443" --> PROXY
  PROXY -- "/v1/* (HTTP)" --> GW
  PROXY -- "/v1/realtime (WS Upgrade)" --> GW
  GW <-- "ZeroMQ IPC + SHM" --> ASR
  GW <-- "ZeroMQ IPC + SHM" --> ATD
  GW <-- "ZeroMQ IPC + SHM" --> VLM
```

---

## 2. Edge Layer: Single-Domain HTTPS + WSS (`:443`)

Never expose raw `43500/43501` ports directly to the public internet. Place **Caddy** or **Nginx** in front of the C++20 gateway so clients only ever configure a single URL such as `https://sky.your-domain.com/v1`:

- `/v1/chat/completions`, `/v1/models`, `/health`, `/live.html` → `http://127.0.0.1:43500`
- `/v1/realtime` → WebSocket Upgrade to `http://127.0.0.1:43501` with proxy buffering disabled and a `3600s` read timeout.
- Both `ummmlx` (`SkyRealtimeWire.buildWebSocketURL`) and `web/live.html` automatically map `https://host/v1` → `wss://host/v1/realtime` over port `443`.

Ready-to-use templates are included in the repository:
- **Caddy (automatic TLS)**: [deploy/Caddyfile.example](../deploy/Caddyfile.example)
- **Nginx (with session-sticky upstream)**: [deploy/nginx-umminfer.conf.example](../deploy/nginx-umminfer.conf.example)

### Fastest Private Team Setup (Zero Public Exposure)

For personal or small-team servers, install **Tailscale** or **WireGuard** on both the GPU host and client Macs:

1. Bind `umm-infer serve` to the node's private Tailscale IP (with `--api-key` or `UMMINFER_API_KEY` set).
2. Point `ummmlx` at `http://<gpu-tailscale-ip>:43500/v1` (RFC 6598 / RFC 1918 private addresses are allowed, or put Caddy in front for `https://`).
3. Result: zero public exposure, zero SSH tunnel disconnects, instant wake-from-sleep reconnect.

---

## 3. GPU Inference Node (`systemd`, 100% Pure C++/CUDA)

Every production inference worker is a native compiled C++/CUDA binary communicating over local POSIX shared memory and ZeroMQ (`ipc:///tmp/umm/*`). No Python model runtime is on the serving path.

1. Keep GPU workers resident under `systemd` (`Restart=always`, `LimitNOFILE=65536`) so models stay warm in VRAM with zero cold start.
2. Require authentication whenever binding beyond `127.0.0.1` by setting `UMMINFER_API_KEY` in `/etc/umminfer/gateway.env` (`chmod 600`).
3. Monitor liveness with `GET http://127.0.0.1:43500/health` and model readiness with `GET http://127.0.0.1:43500/v1/models`.

See [deploy/systemd/umminfer-gateway.service.example](../deploy/systemd/umminfer-gateway.service.example) for a drop-in unit template.

---

## 4. Multi-User Scaling: Session-Sticky Routing & Two-Tier Models

### Session-Sticky Routing (Mandatory)

Each active `/v1/realtime` desktop session maintains a **stateful Rolling Visual KV Cache** inside its VLM worker. Standard stateless round-robin load balancing breaks mid-session KV continuity.

- Route every WebSocket connection by a deterministic sticky key (`session_id` query/header or consistent client hash) to a pinned GPU replica/slot until the session closes.
- Drain nodes gracefully by rejecting new sessions first while letting existing WebSocket sessions finish cleanly.

### Two-Tier Model Routing (Cost + Extreme Speed)

| Tier | Model | Footprint | Best For |
| :--- | :--- | :--- | :--- |
| **Fast Default / 30 FPS Reflex** | `Inkling-2-Mini` (1–3× GPU interleaved pool) | 1 GPU (`~19.5 GB`) or 3× GPUs (`18.4–25.4 ms` p50) | Everyday desktop control, continuous `30 FPS` monitoring, high-concurrency office tasks |
| **Frontier Reasoning / Creation** | `DeepSeek-V4.1` (TP=4) | 4 GPUs | Deep coding, multi-round visual debugging, complex PPT/video/spreadsheet pipelines, hard planning |

Expose both under the same edge domain and switch via the `model` field without changing client URLs.

---

## 5. Thin Client & Persistent macOS Code Signing

- **Local Execution & Safety Boundary**: Screen capture (`30 FPS` incremental diff), `CGEvent` input injection, instant human override (`HumanPriorityGuard` + double-`Esc`), and high-risk **Guardian approval dialogs** execute locally on the user's machine. High-risk actions (payments, destructive shell commands, external sends) never run without explicit local user confirmation.
- **Persistent macOS Permissions (TCC)**: macOS binds Screen Recording, Accessibility, and Microphone grants to the app's **code-signing Designated Requirement**, not its file path. Always build and install `ummmlx` with a persistent certificate (e.g. local self-signed `"ummmlx Dev"` or Apple Developer ID + notarization):

```sh
clients/ummmlx/Scripts/build.sh release --install
```

Never overwrite `/Applications/ummmlx.app` with ad-hoc (`codesign --sign -`) signatures, which change the `cdhash` on every rebuild and force users to re-grant macOS permissions.
