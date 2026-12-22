# 7.5 ms Screen Control, 570 tok/s Coding, and 400G GPUDirect RDMA in Pure C++ and CUDA

Open-source code and raw benchmark logs: https://github.com/thinkseek/ummInfer

---

## Background

When we first built a local desktop agent in pure C++ and CUDA, it worked, yet it felt slow. Clicking a button took 1.3 to 1.7 seconds, and editing code or playing a real-time game lagged behind the screen.

Removing Python from the serving path eliminated orchestration stalls, but it was not enough. Passing 60 actions per second and sharing visual memory across GPUs required fixing four deeper bottlenecks inside the CUDA kernels, the network fabric, and the voice safety loop.

Four focused engineering sprints on Hopper H20 GPUs moved every headline metric:

- **Reflex speed**: `Inkling-2-Mini` reached **7.5 ms p50**, or **133.3 Action FPS**, at 112px and **18.1 ms p50**, or **55.2 Action FPS**, at 336px HD under live 60 FPS video.
- **Frontier desktop control**: `DeepSeek-V4.1` dropped to **58.2 ms p50** on 160px reflex, **173.3 ms p50** on 1280×720 desktop clicks at **0.0 px** error, and **572 tok/s** peak coding decode.
- **Cross-GPU visual KV pool**: Live `Inkling-2-Mini` HBM3 KV slabs now migrate over 400G RoCEv2 GPUDirect RDMA in **2.78 ms** at **390.3 Gbps** with bit-exact visual Q&A parity.
- **Spoken safety control**: Destructive shortcuts like `cmd+delete` now accept spoken approvals and cancellations without freezing the confirmation card.

---

## Reflex Bottlenecks

In our earlier three-GPU pool, `Inkling-2-Mini` averaged 18.4 ms to 25.9 ms per decision under live video. Breaking past 60 FPS meant finding where compute sat idle.

We first tried running two worker processes on each GPU to form six lanes. SM contention doubled single-lane prefill time from 73 ms to 156 ms, erasing the lane gain completely.

Kernel profiling pointed to two real causes instead:

1. **Idle SMs in attention**: Standard FlashAttention-2 launched only 24 thread blocks across 78 SMs during short visual prefill steps, leaving two-thirds of each GPU unused.
2. **Phantom prompt bloat**: Compact reflex turns still appended duplicate warning hints, injecting 467 extra tokens and 120 ms latency spikes mid-game.

We added **Hopper SM90 Split-KV FlashAttention-2** in `native/inkling2/inkling2_kernels.cu`, splitting KV sequences across 4 or 8 parallel partitions before a lightweight combine kernel. We also expanded the gateway pool to 8 lanes via `--vlm-extra-lane` and stripped duplicate warning fields from single-token reflex turns.

$$T_{\text{cadence}} \approx \frac{T_{\text{vision}} + T_{\text{split-kv prefill}}}{N_{\text{lanes}}} + T_{\text{sync}}$$

Cutting single-lane prefill time and eliminating prompt spikes let three dedicated GPUs exceed 60 FPS without process sharing.

![Single-Stream Latency Cascade on Hopper H20](diagram_1_reflex_60fps.png)

Measured end-to-end on deterministic pure-pixel `2048` under continuous 60 FPS video with zero hidden game state:

| Configuration | Resolution | Decision p50 | Action FPS | Valid Interval | Time to 128 | Valid Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2-Pass XML Baseline | 448px | 1,745 ms | 0.6 | — | 188.6 s | 87.6% |
| Wave 170 3-GPU Pool | 112px | 25.9 ms | 38.6 | 28.1 ms | 4.37 s | 82.2% |
| Wave 172 Split-KV FA2 | 112px | **7.5 ms** | **133.3** | **10.6 ms** | **1.85 s** | 81.4% |
| Wave 172 Split-KV FA2 | 336px HD | **18.1 ms** | **55.2** | **20.1 ms** | **2.74 s** | **84.8%** |
| Wave 172 Split-KV FA2 | 512px | 35.4 ms | 28.2 | 39.0 ms | 6.59 s | 80.1% |

At 336px HD, carrying nine times more pixels than 112px, the upgraded engine runs faster than our prior 112px setup and reaches Tile 128 in 2.74 seconds.

---

## Frontier Vision and Decode

Compact reflex models handle fast games, while full engineering tasks require a frontier model that reads dense interfaces, edits multiple files, and clicks small targets accurately. For that workload we serve `DeepSeek-V4.1` across 4×H20 GPUs in pure C++ and CUDA.

Three bottlenecks slowed `DeepSeek-V4.1` down on real desktops: CPU JPEG decoding, BF16 vision transformer GEMMs, and disabled speculative decoding whenever sampling temperature exceeded zero.

We addressed all three while preserving exact task accuracy:

- **Hardware JPEG decode**: `image_decode_util.hpp` loads `libnvjpeg.so` dynamically at runtime to decode JPEG frames on GPU, falling back to `stb_image` only for PNGs or non-CUDA hosts.
- **FP8 E4M3 TensorCore ViT**: Vision transformer and aligner projections in `dsv41_vision.cu` quantize activations on-device and execute FP8 `cublasLtMatmul` inside captured CUDA Graphs.
- **Zero-sync vision positions**: Removing four synchronous device-to-host copies in `engine.cu` eliminated mid-frame CPU stalls.
- **Stochastic TP4 DSpark**: Sharded Lamport mailboxes perform exact rejection sampling across ranks without full-vocabulary AllGather, unlocking `k=5` speculative decoding at `temperature > 0`.

We also tested fusing the Lamport AllReduce into prefill layers for `m > 8`. Lower occupancy slowed prefill by 4.5 ms, so we reverted that branch immediately.

Live 4×H20 results show consistent gains across reflex clicks, full-screen grounding, and multi-file coding:

| Workload | Previous | Upgraded | Speedup | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| 160px 1-Token Reflex | 127.9 ms | **58.2 ms** | 2.20× | 92.7% valid |
| 160px Time to Tile 64 | 10.10 s | **3.64 s** | 2.77× | 92.7% valid |
| 1280×720 Desktop Click | 237.9 ms | **173.3 ms** | 1.37× | 0.0 px error |
| Stochastic Decode `temp=0.6` | 1,698 ms | **540 ms** | 3.14× | Exact match |
| SkyDive-Bench Ultra `T13` | 18.13 s | **5.5 s** | 3.30× | 28/28 passed |

Across a 48-step continuous endurance run, `DeepSeek-V4.1` held vision encoding at **22.7 ms**, prefill at **94–99 ms**, and decode at **500–572 tok/s** with zero freezes.

---

## GPUDirect RDMA Memory

Inside one server, NVLink CUDA IPC shares visual KV caches between GPUs in under 2 milliseconds. Once prefill and decode workers sit on separate machines, bouncing KV caches through host RAM over TCP breaks real-time budgets.

We built a dependency-free C++20 GPUDirect RDMA transport in `gdr_transport.cpp` directly on top of `libibverbs` and `nvidia_peermem`. A strict device-memory check confirms every registered pointer lives in HBM3, eliminating silent fallback to host buffers.

On an 8×H20 server equipped with 400G RoCEv2 NICs, standalone transfers reached **391.2 Gbps** on one rail and **774.4 Gbps** across two rails, running **2.77×** faster than host-staged RDMA.

We then wired `GdrRegisteredRegion` directly into `Inkling-2-Mini`'s live HBM3 visual KV slabs through four control-plane ops: `kv_gdr_init`, `kv_gdr_connect`, `kv_export_gdr`, and `kv_import_gdr`.

![Zero-Copy 400G GPUDirect RDMA Visual KV Pool](diagram_2_gdr_kv_fabric.png)

To validate on a live model instead of synthetic memory, we ran two separate `Inkling-2-Mini` engines on `GPU 1` with `mlx5_1` and `GPU 2` with `mlx5_2` across a 400G Top-of-Rack switch:

1. Node A ingested a 1280×720 JPEG displaying `GDR-RDMA-774G-LIVE`, writing 617 visual tokens into **129.11 MiB** of live HBM3 KV cache in 370 ms.
2. Node A packed the registered HBM3 slab in **0.627 ms**, and Node B pulled it via one-sided 4-QP `RDMA_READ` in **2.775 ms** at **390.3 Gbps** and **48.79 GB/s**, hitting 97.6% of wire line rate.
3. Node B unpacked the KV slab into its live session in **0.425 ms**. Total migration took **3.83 ms**, running **96.6×** faster than re-encoding pixels on Node B.
4. Both nodes answered the exact same text-only question with zero pixels ever sent to Node B.

Both Node A and Node B answered **`GDR-RDMA-774G-LIVE`** identically. The kernel `/sys/module/nvidia_peermem/refcnt` counter stepped cleanly from `0 → 2 → 4 → 0` with zero leaked memory registrations.

---

## Voice Safety Gate

Daily desktop testing surfaced a frustrating failure mode. Whenever the agent proposed a destructive shortcut like `cmd+delete`, our Guardian safety gate held execution and displayed a confirmation card, yet speaking an approval triggered voice barge-in and left the card stuck on screen.

Reaching for a small confirmation button breaks hands-free voice control. We fixed the entire state transition across the C++20 gateway and the native SwiftUI client.

![Non-Blocking Guardian Safety Gate with Spoken Approval](diagram_3_voice_duplex_safety.png)

Three focused changes resolved the stall permanently:

- **Keep waiting state alive on speech**: `on_speech_started` in `realtime_api.cpp` now preserves `pending_safety_check_id` when the user begins talking.
- **Deny-first voice classifier**: `sky_classify_safety_decision` in `sky_intent.hpp` evaluates negative phrases before positive words so `don't allow` or `不要继续` can never trigger execution.
- **Guaranteed overlay clear**: `SkyLiveController.swift` always clears `pendingGuardian` and updates the floating overlay upon receiving `computer.safety.finished`, regardless of whether the decision came from a click or speech.

Speaking any unrelated request cancels the pending safety card automatically and starts the new task without hanging.

---

## Tradeoffs and Limits

Each layer brings clear operational boundaries:

| Component | Best Fit | Boundary |
| :--- | :--- | :--- |
| Split-KV Reflex Pool | Sub-10 ms single-stream games | Scales to 8 dedicated GPUs |
| FP8 ViT and Stochastic DSpark | Low-latency 720p UI and coding | Requires Hopper SM90 TensorCores |
| 400G GPUDirect RDMA KV Pool | Cross-node KV migration | Intra-node stays on NVLink IPC |
| Spoken Guardian Gate | Hands-free destructive approvals | Short explicit allow or deny phrases |

Keeping every inference worker and serving layer in compiled C++20 and CUDA keeps performance transparent. Every microsecond shows up in the profiler, every regression gets reverted on the spot, and every metric above comes straight from live H20 hardware runs.
