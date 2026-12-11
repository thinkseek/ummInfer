# ummInfer Hot-Reload Architecture (RSInfer-Style Microkernel + State/Logic Split)

This document defines the three-phase live hot-reload architecture for `ummInfer`: updating control-plane logic, external Python stage inference logic, and native C++/CUDA kernels/schedulers in **1–5 seconds** while keeping GPU model weights (60–224+ GiB), KV/prefix cache pools, and communication groups resident in HBM.

---

## 1. Core Principle: Microkernel + Strict State/Logic Separation

`ummInfer` already separates the thin HTTP/WS/ZMQ control plane (`umm-infer`) from independent GPU stage processes (`asr`, `tts`, `qwen38`, `video`, `h3`, `inkling2`). Live hot reload extends this physical separation inside each layer:

| Layer | Resident **State Units** (Never Destroyed on Hot Reload) | Hot-Swappable **Logic Units** | Target Reload |
|---|---|---|---|
| **P1: Control Plane** (`umm-infer` + `umminfer_service.py`) | Live GPU worker processes (all HBM weights + KV pools), ZMQ/TCP endpoints, IPC directory, supervisor state | HTTP/WS handlers (`src/serve/*`), pipeline routing & policy (`src/pipeline/*`), static Web UI (`web/`), service config | **1–2 s** (0 MiB GPU reload) |
| **P2: Python External Stages** (`umminfer_h3_image_stage.py`, `umminfer_h3_video_stage.py`, `umminfer_inkling2_stage.py`, `umminfer_flux2_stage.py`) | `StageStateHolder`: resident GPU `pipe` / `transformer` / `vae` / `text_encoder` weights, CUDA streams, ZMQ sockets, active request ledger | `ReloadableLogicUnit`: prompt prep, denoise/sampling loop, TeaCache/anchor policies, post-processing & muxing | **1–3 s** (127 GiB H3 weights resident) |
| **P3: Native C++/CUDA Stages** (`native/qwen38`, `native/video`, `native/tts`, `native/asr`) | Microkernel host + `RuntimeStateHeader`: weight device pointers, KV/prefix cache pools, CUDA streams, ZMQ transport, active job ledger | Versioned CPU scheduler/sampling `.so` + CUDA Driver API `CUmodule` (`.cubin`/PTX) kernels protected by **O(1) CUDA Graph Guard** | **2–5 s** (60 GiB Qwen3.8 weights & KV resident) |

---

## 2. Explicit Dependency Graph & Five-Rung Action Ladder

Every reload transaction declares its changed unit(s) against a static dependency graph with four typed edges (`data`, `call`, `state`, `layout`) and maps the minimal affected closure onto a deterministic Action Ladder (`L0`–`L4`):

| Rung | Trigger / Change Scope | Drain Required? | CUDA Graph Action | Reload Mechanism | Failure Mode |
|---|---|---|---|---|---|
| **`L0_CONFIG`** | Sampling/routing/TeaCache/policy thresholds only | No | None | Atomic read-only snapshot swap (`incarnation++`) | Reject invalid config before swap |
| **`L1_CONTROL_PLANE`** | `umm-infer` binary, `src/serve/*`, `src/pipeline/*`, `web/*`, server config | **Yes** (`POST /admin/drain` until `in_flight == 0`) | None (GPU stages untouched) | Terminate & respawn `umm-infer` ONLY; resident stages auto-re-announce `stage_ready` | Auto-rollback to previous binary + config; `undrain` on drain timeout |
| **`L2_LOGIC_RELOAD`** | Python external stage stateless logic module | **Yes** (wait active request to finish) | None (PyTorch eager) or re-compile on gen bump | 2PC `control_reload` (`PREPARE` load+verify -> `COMMIT` atomic swap) | `ABORT` restores previous logic handler; `StateHolder` untouched |
| **`L3_NATIVE_KERNEL`** | Native C++ scheduler `.so` or CUDA `.cubin`/`CUmodule` kernel | **Yes** (wait active decode/denoise batch to drain) | **O(1) CUDA Graph Guard** invalidates & recaptures stale `decode_graphs[slot]` | 2PC `PREPARE` -> `dlopen`/`cuModuleLoadData` -> `logic_generation++` -> `COMMIT` | `ABORT` unloads candidate, restores prior generation |
| **`L4_COLD_RESTART`** | KV cache memory layout, weight quantization format, tensor-parallel topology, ABI major version | **Refused in-place** | Full process teardown | **Fail-closed**: hot reload explicitly refuses and reports `cold_restart_required` | Zero partial state mutation |

---

## 3. Protocol Contracts

### 3.1 P1 Control-Plane Drain & Atomic Rollback (`src/serve/openai_api.cpp` + `python/umminfer_service.py`)

1. **Admission Drain Endpoints** (protected by the same loopback/API-key boundary as `/v1/*`):
   - `POST /admin/drain`: atomically sets `draining_ = true`.
     - `/ready` immediately returns `503 {"status":"draining"}`.
     - `/health` returns `200 {"status":"draining","draining":true,"in_flight":N}`.
     - New inference requests (`/v1/chat/completions`, `/v1/audio/*`, `/v1/images/*`, `/v1/videos*`, `/v1/visual/render`, `/v1/realtime`) are rejected with `503` and `Retry-After: 1` (`{"error":{"type":"draining","message":"server is draining for hot reload"}}`).
     - In-flight requests already admitted continue to normal completion.
   - `POST /admin/undrain`: atomically clears `draining_ = false`, immediately restoring normal admissions (used on drain timeout or aborted reload).
2. **Supervisor Hot-Swap State Machine** (`umminfer_service.py --config <cfg> reload` & `SIGHUP`):
   - **Pre-flight**: validate new config & verify target `umm-infer` binary exists and is executable before disturbing traffic.
   - **Drain**: call `POST /admin/drain`, poll `/health` until `in_flight == 0` within `drain_timeout_s`. On timeout -> call `POST /admin/undrain`, record `status="drain_timeout_aborted"`, keep old server serving with zero dropped requests.
   - **Swap**: terminate ONLY `server` (all native and external GPU stage processes remain alive and resident). Spawn new `server`.
   - **Verify**: poll `/ready` until `200` within `ready_timeout_s` (resident stages re-announce `stage_ready` via heartbeat).
   - **Atomic Rollback**: if new `server` exits or fails `/ready`, kill it, restore prior config/argv, respawn prior `server`, wait for `/ready == 200`, and record `status="rolled_back"` in `state.json`.
   - **Incarnation Ledger**: `state.json` records `incarnation` (monotonically incremented on successful commit) and `last_reload` (`status`, `elapsed_ms`, `drain_ms`, `swap_ms`, `stages_preserved`).

### 3.2 P2 Python External Stage Two-Round Commit (`python/umminfer_hot_reload.py`)

- **Strict State/Logic Boundary**: GPU weights, pipelines, CUDA streams, and ZMQ sockets live exclusively in `StageStateHolder`. Reloadable logic units receive a read-only `state` handle per request and store zero cross-request GPU state.
- **Two-Round Commit Barrier (2PC)**:
  1. **`PREPARE(tx_id, target_incarnation, unit_name, module_path, expected_sha256, rung)`**:
     - Reject `L4_COLD_RESTART` fail-closed.
     - Verify file SHA-256, load candidate module in an isolated namespace, run contract/signature self-check.
     - Enter drain barrier (wait for active inference request to settle).
     - Reply `PREPARE_OK` (or `PREPARE_REJECT` with reason).
  2. **`COMMIT(tx_id)`**:
     - Atomically swap active logic pointer, set `incarnation = target_incarnation`, release drain barrier, reply `COMMIT_OK` with `weights_preserved=True`.
  3. **`ABORT(tx_id)`**:
     - Discard staged candidate, release drain barrier, retain prior `incarnation`, reply `ABORT_OK`.

### 3.3 P3 Native C++/CUDA O(1) CUDA Graph Guard (`include/umminfer/native/hot_reload_abi.hpp` + `native/qwen38/engine.cu`)

- **Why Required**: Captured CUDA graphs (`decode_graphs[kMaxBatch]` in `native/qwen38/engine.cu`) bake kernel function pointers and device addresses directly into the instantiated `cudaGraphExec_t`. Replaying a graph captured under generation `g` after switching to logic generation `g + 1` causes silent precision corruption or illegal memory access.
- **O(1) Guard Contract**:
  - Every graph slot carries `CudaGraphGuard { uint64_t captured_logic_gen; uint64_t captured_layout_epoch; bool valid; }`.
  - Before every `cudaGraphLaunch`:
    ```cpp
    if (!guard.is_valid(active_logic_gen, active_layout_epoch)) {
      destroy_and_recapture(slot);
    }
    ```
  - Steady-state overhead: **two 64-bit integer comparisons (O(1), < 1 ns)**.
  - Safe kernel unloading: future `L3` GPU kernel swaps use CUDA Driver API `cuModuleLoadData` / `cuModuleUnload` on `.cubin`/PTX modules AFTER all active batches drain and all stale `cudaGraphExec_t` instances are destroyed — avoiding unsafe `dlclose` on CUDART shared libraries.

---

## 4. Implementation Roadmap & Verification Gates

- **Phase P1 (Workstream H1)**: `POST /admin/drain`, `POST /admin/undrain`, draining 503 gate, `umminfer_service.py` drain + hot-swap + atomic rollback + `incarnation` telemetry + full C++/Python contract tests + live SM90 5-GPU 1–2s reload measurement.
- **Phase P2 (Workstream H2)**: `python/umminfer_hot_reload.py` (dependency graph, `L0`–`L4` action ladder, `StageStateHolder`, `ReloadableLogicUnit`, 2PC coordinator) + wired into `umminfer_h3_image_stage.py`, `umminfer_inkling2_stage.py`, and shared `umminfer_stage_runtime.py` + offline & real-ZMQ unit test suite (`tests/hot_reload_p2_test.py`).
- **Phase P3 Foundation (Workstream H3)**: `include/umminfer/native/hot_reload_abi.hpp` + O(1) `CudaGraphGuard` wired into `native/qwen38/engine.hpp/.cu` + host unit tests & SM90 CUDA build verification.
- **Phase P3b Native `.cubin` Kernel Hot-Load (Workstream K1)**: `native/common/cuda_kernel_hotload.{hpp,cpp}` (dynamic `dlopen("libcuda.so.1")` Driver API loader + built-in FIPS 180-4 SHA-256), standalone 32-kernel `native/qwen38/qwen38_gemm_hot.cu` pack, deadlock-free `EngineDrainGuard` + `reload_gemm_cubin()` / `rollback_gemm_cubin()`, loopback/IPC `--kernel-reload-endpoint` control server in `native/stage_cli/qwen38_stage.cpp`, and `tools/umminfer_kernel_iterate.py` CLI.

---

## 5. Live SM90 5-GPU Verification (P1 Zero-Weight-Reload)

Measured on the live 5-GPU resident serving stack (`ASR` + `TTS` on GPU 2, `Qwen3.8-27B` on GPU 3, `MiniMax-H3-Image` dual-GPU on GPUs 4–5, `Wan2.2-TI2V-5B` on GPU 6; **~224 GiB total HBM resident**):

| Metric | Full Cold Start (5-GPU 224 GiB) | Live P1 Hot Reload (`umminfer_service.py reload`) |
|---|---|---|
| Ready latency | **406,000 ms** (6m 46s) | **`361 ms`** (`drain_ms=51`, `swap_ms=202`, CLI wall `834.2 ms` — **1,125× faster**) |
| GPU weight reload | 224 GiB | **0 MiB** (`stages_preserved=true`) |
| Incarnation / status | `1` | `2` / `committed` |
| Control plane (`server`) | Swapped atomically | New PID, uptime `0.5 s`, immediate `/v1/chat/completions` 200 OK |
| Resident GPU stages (5/5) | Cold-loaded | All 5 PIDs (`asr`, `tts`, `qwen38`, `video`, `h3-image` container) & HBM allocations **100% unchanged** (`restarts=0`) |

---

## 6. Live SM90 P3b `.cubin` Kernel Hot-Load & Evolution Proof

Measured on a live resident 60 GiB `Qwen3.8-27B` stage (`umm-native-stage-qwen38` + `--kernel-reload-endpoint`) across **50 consecutive live incarnations** (36 distinct GEMV kernel variants evaluated in ~12 minutes without restarting the stage or reloading weights):

| Metric | Cold Engine Rebuild + 51 GiB Weight Load | Live P3b `.cubin` Hot-Reload (`tools/umminfer_kernel_iterate.py`) |
|---|---|---|
| Single `.cubin` compile (`nvcc --cubin -arch=sm_90 -O3`) | ~30 s full link + 341.7 s weight load | **`2,658 ms`** (32-kernel `qwen38_gemm_hot.cu`, `411 KiB` `.cubin`) |
| Live GPU kernel swap (`cuModuleLoadData` + drain + graph invalidate + `cuModuleUnload`) | **341,738 ms** (5m 42s cold load) | **`10.89 ms`** (`drain 0.036 ms`, `load 9.22 ms` — **>27,000× faster** than cold reload; **>110×** including `nvcc` compile) |
| Live rollback to built-in kernels | Full restart | **`1.19 ms`** |
| GPU weight reload / PID stability | 50.96 GiB / new PID | **0 MiB** (`weights_preserved=true`, same PID across 50 incarnations, `33,437` CUDA Graph replays) |
| Output parity | Reference | **100% bit-exact** (`parity_ok=true`, identical greedy token SHA-256) |
| Champion GEMV speedup promoted to `qwen38_gemm*.cu` | `m=1`: `18.18 ms/tok` (`55.0 tok/s`) · `m=4`: `29.28 ms` (`136.6 agg tok/s`) · `m=8`: `54.37 ms` (`147.1 agg tok/s`) | `m=1`: **`16.92 ms/tok` (`59.1 tok/s`, +7.4%, 3,234 GB/s)** · `m=4`: **`25.84 ms` (`154.8 agg tok/s`, +13.3%)** · `m=8`: **`41.91 ms` (`190.9 agg tok/s`, +29.8%)** |

---

## 7. Universal 5/5 Flagship P3b `.cubin` & P3c Native C++ Logic `.so` Verification

### 7.1 Universal P3b `.cubin` Live Hot-Reload Across All 5 Pure C++/CUDA Flagship Stages

Every flagship native stage binary shares `native/stage_cli/kernel_reload_server.hpp` (`--kernel-reload-endpoint`, loopback TCP or POSIX IPC, 4-op JSON protocol `status` / `reload` / `rollback` / `ping` with fail-closed SHA-256 + `CudaGraphGuard` invalidation):

| Flagship Stage | Engine / Hot-Pack | `.cubin` Compile (`nvcc -arch=sm_90a -O3`) | Live Swap Latency | Weight Reload | End-to-End Parity |
| --- | --- | --- | --- | --- | --- |
| **`umm-native-stage-inkling2`** | `native/inkling2` (`Inkling-2-Mini`) | `0.74 s` | **`0.79–1.47 ms`** | `0 MiB` | 100% bit-exact tokens (9/9 golden argmax) |
| **`umm-native-stage-h3-image`** | `native/h3` (`MiniMax-H3-Image`) | `~1.0 s` | **`1.10 ms`** | `0 MiB` | 100% bit-exact PNG (`PSNR=inf`) |
| **`umm-native-stage-h3-video`** | `native/h3_video` (`MiniMax-H3`) | `~1.2 s` | **`1.84 ms`** | `0 MiB` | 100% bit-exact MP4 + WAV (`PSNR=inf`) |
| **`umm-native-stage-asr`** | `native/umm_asr_native` (`Qwen3-ASR-1.7B`) | `~0.9 s` | **`1.44 ms`** | `0 MiB` | 100% word-exact EN/ZH |
| **`umm-native-stage-tts`** | `native/tts` (`Qwen3-TTS-12Hz-1.7B`) | `~1.1 s` | **`1.98 ms`** | `0 MiB` | 100% bit-exact PCM (`0` sample diff) |

### 7.2 Phase P3c: Native Engine C++ Logic `.so/.dylib` Hot-Reload (`native/inkling2/inkling2_logic_plugin.{hpp,cpp}`)

P3c extends the State/Logic split to **host-side engine C++ orchestration logic** (sampling/decode policy, stop/EOS decision, thinking-block filter, MTP acceptance policy) without restarting the stage or unloading GPU weights:

- **Strict C-ABI Versioned Vtable (`InklingLogicPluginV1`)**: Exported via `extern "C" const InklingLogicPluginV1* umm_inkling2_logic_plugin_v1(void)` with `abi_version`, `struct_size`, `policy_revision`, and `logic_abi_tag`.
- **Fail-Closed `InklingLogicHotLoader`**:
  - Enforces FIPS 180-4 SHA-256 verification before `dlopen(..., RTLD_NOW | RTLD_LOCAL)`, ABI version & `struct_size` check, and required symbol check (bad SHA / bad ABI / missing symbol reject cleanly with zero state mutation and zero handle leak).
  - Atomic `std::atomic<const InklingLogicPluginV1*>` swap + monotonic `logic_generation++` + O(1) `CudaGraphGuard` invalidation + deferred retired-handle drain (`dlclose` only after active requests drain).
  - One-step `rollback_logic_so()` back to the compiled-in default policy.
- **Verified Measurements (`native/inkling2/test_logic_plugin_hotreload.cpp` + live `umm-native-stage-inkling2` ZMQ stage)**:
  - **Standalone Linux SM90 (`test_logic_plugin_hotreload`)**: `.so` compile **`238 ms`**, live `v1 → v2` swap **`0.12 ms`**, rollback **`0.001 ms`**, **96/96 checks PASS**, 20-cycle `RSS Δ = 0 KiB`, `dlopen/dlclose` balanced (`24/24`), zero stale `/proc/self/maps` mappings after drain.
  - **Live Production ZMQ Stage (`umm-native-stage-inkling2` + `inkling2_p3c_stage_test`)**: `reload_logic_so` **`0.175 ms`** (`< 2 ms`, `0 MiB` weight reload), `rollback_logic_so` **`0.00057 ms`**, bad-SHA fail-closed, live deny-all policy switches both SSE deltas and non-streaming terminal `content` to `""` cleanly and restores coherent output after rollback; coexists cleanly with P3b `reload_cubin` (`1.44–1.76 ms` warm) on the same stage process.
  - **Dual P3b in Co-Resident `umm-native-stage-h3-unified`**: Both `--image-kernel-reload-endpoint` and `--video-kernel-reload-endpoint` hot-reload independently inside the single 2-GPU shared-Qwen3VL process with 100% SHA-256 bit-exact PNG & MP4+AAC outputs.
  - **macOS & Ubuntu CI**: `inkling2_logic_plugin_test` (95/95) and `inkling2_p3c_stage_test` (71/71) run automatically in CTest on every push.
