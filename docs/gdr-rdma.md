# GPUDirect RDMA (GDR) RoCEv2 Transport & Hopper Benchmark

Side-branch experiment (`feat/gdr-rdma-relay`) implementing a **100% pure C++/CUDA GPUDirect RDMA transport core** (`libibverbs` + CUDA Runtime + `nvidia_peermem`) and `ummInfer` `Relay` adapter (`"gdr_rdma"`), verified live on an 8×H20 server with 4×400 Gbps RoCEv2 ConnectX NICs.

## 1. Architecture & Code Layout

- **[gdr_transport.hpp](file:///Users/bytedance/code/ummInfer/include/umminfer/relay/gdr_transport.hpp)** / **[gdr_transport.cpp](file:///Users/bytedance/code/ummInfer/src/relay/gdr_transport.cpp)**: Dependency-free C++20 GPUDirect RDMA core (no `libzmq` / `libmsgpackc` required, so native CUDA inference stages and standalone Hopper benchmarks link it directly):
  - `GdrDeviceBuffer` & `GdrRegisteredRegion`: registers `cudaMalloc` HBM3 memory directly via `ibv_reg_mr` (`nvidia_peermem`). Enforces `cudaPointerGetAttributes() == cudaMemoryTypeDevice` (`strict_device_memory = true`) — **zero silent fallback to host bounce**.
  - `GdrRdmaChannel`: Reliable-Connected (`IBV_QPT_RC`) RoCEv2 transport with 4096-byte MTU, auto-detected sysfs lossless PFC `traffic_class` (`/sys/class/infiniband/<dev>/tc/1/traffic_class`), multi-QP 4 KiB-aligned striping (`plan_gdr_stripes`), one-sided `RDMA_WRITE`, `RDMA_WRITE_WITH_IMM` doorbell notifications, one-sided `RDMA_READ`, and chained multi-layer scatter/gather batches (`rdma_write_batch_sync` / `rdma_read_batch_sync`).
- **[gdr_rdma.hpp](file:///Users/bytedance/code/ummInfer/include/umminfer/relay/gdr_rdma.hpp)** / **[gdr_rdma_relay.cpp](file:///Users/bytedance/code/ummInfer/src/relay/gdr_rdma_relay.cpp)**: `GdrRdmaRelay : public Relay` wired into `create_relay("gdr_rdma", config)` ([relay.cpp](file:///Users/bytedance/code/ummInfer/src/relay/relay.cpp)) with `CreditAllocator` bounded pre-registered GPU slots, native zero-copy `put_device`/`get_device`, and MessagePack `Value` endpoint handshake serialization (`gdr_endpoint_to_value` / `gdr_endpoint_from_value`).
- **[gdr_rdma_bench.cu](file:///Users/bytedance/code/ummInfer/tests/gdr_rdma_bench.cu)**: Standalone pure C++/CUDA hardware proof & 5-suite benchmark binary.

## 2. Measured Hardware Topology (Live 8×H20 Host)

- **GPUs**: 8× NVIDIA H20 (95.2 GiB HBM3, NV18 NVLink), CUDA 12.9.86, `nvidia_peermem` loaded.
- **RoCEv2 Fabric**: 4× 400 Gbps (`4X NDR`, MTU 4096, `gid_index = 3`, lossless PFC `Global tclass = 236`) ConnectX HCAs with `PIX` (single PCIe switch) affinity:
  - Rail-1: `GPU 1 (PCI 0000:65:03)` ↔ `mlx5_1` (`::ffff:26.46.242.66`) → ToR Switch → `mlx5_2` (`::ffff:26.46.246.66`) ↔ `GPU 2 (PCI 0000:67:02)`
  - Rail-2: `GPU 4 (PCI 0000:69:02)` ↔ `mlx5_3` (`::ffff:26.46.250.66`) → ToR Switch → `mlx5_4` (`::ffff:26.46.254.66`) ↔ `GPU 6 (PCI 0000:6b:02)`

## 3. Hardware Zero-Copy Proof & Bit-Exact Verification

All 5 hardware checks passed with **0 bit mismatches** while live `DeepSeek-V4.1` and `Inkling-2-Mini` serving processes remained active and unaffected:

| Verification Check | Observed Result |
| --- | --- |
| `/sys/module/nvidia_peermem/refcnt` lifecycle | `0` (before) → `2` (`+2` during GPU MR registration) → `0` (clean teardown, zero leak) |
| `RDMA_WRITE` 256 MiB (4 QPs, GPU 1 → GPU 2) | **PASS (BIT-EXACT, mismatches = 0)** |
| `RDMA_WRITE_WITH_IMM` 4 MiB (`imm = 0xcafe1234`) | **PASS (BIT-EXACT, imm exact, mismatches = 0)** |
| `RDMA_READ` 256 MiB (4 QPs, GPU 2 ← GPU 1) | **PASS (BIT-EXACT, mismatches = 0)** |
| Rail-2 `RDMA_WRITE` 256 MiB (GPU 4 → GPU 6) | **PASS (BIT-EXACT, mismatches = 0)** |
| External `cudaMalloc` KV-slab `ibv_reg_mr` (16 MiB) | **PASS (BIT-EXACT, mismatches = 0)** |
| `strict_device_memory` host pointer rejection | **PASS (rejected, zero silent host fallback)** |

## 4. Single-Rail 400G Latency & Bandwidth Sweep (GPU 1/`mlx5_1` → GPU 2/`mlx5_2`)

| Payload Size | GDR WRITE 1-QP (`p50 µs` / Gbps) | GDR WRITE 4-QP (`p50 µs` / Gbps) | GDR READ 4-QP (`p50 µs` / Gbps / GiB/s) | Host-Staged 4-QP (`p50 µs` / Gbps) | NVLink P2P Ref (`p50 µs` / GiB/s) | GDR vs Host Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 11.2 µs / 2.9 | 11.2 µs / 2.9 | 11.3 µs / 2.9 / 0.3 | 27.8 µs / 1.2 | 7.8 µs / 0.5 | **2.48×** |
| 64 KiB | 15.0 µs / 34.8 | 13.6 µs / 38.6 | 13.8 µs / 38.1 / 4.4 | 32.8 µs / 16.0 | 8.0 µs / 7.6 | **2.42×** |
| 256 KiB | 19.7 µs / 106.4 | 18.3 µs / 114.6 | 17.6 µs / 119.1 / 13.9 | 45.2 µs / 46.4 | 8.6 µs / 28.3 | **2.47×** |
| 1 MiB | 35.8 µs / 234.2 | 34.3 µs / 244.7 | 33.6 µs / 249.9 / 29.1 | 91.4 µs / 91.8 | 10.6 µs / 92.5 | **2.67×** |
| 4 MiB | 100.3 µs / 334.6 | 98.8 µs / 339.6 | 97.8 µs / 343.0 / 39.9 | 269.9 µs / 124.3 | 18.6 µs / 210.5 | **2.73×** |
| 16 MiB | 358.9 µs / 374.0 | 357.2 µs / 375.7 | 355.1 µs / 378.0 / 44.0 | 985.3 µs / 136.2 | 51.6 µs / 302.5 | **2.76×** |
| 64 MiB | 1,398.1 µs / 384.0 | 1,388.1 µs / 386.8 | 1,382.1 µs / 388.5 / 45.2 | 3,850.9 µs / 139.4 | 179.3 µs / 348.6 | **2.77×** |
| 256 MiB | 5,544.5 µs / 387.3 | 5,529.5 µs / 388.4 | **5,489.4 µs / 391.2 / 45.5** | 15,301.5 µs / 140.3 | 685.7 µs / 364.6 | **2.77×** |

- **Line-rate efficiency**: Single-rail GDR reaches **391.2 Gbps (45.5 GiB/s) = 97.8% of 400 Gbps wire line rate**, sustaining **2.42×–2.77×** lower latency and higher bandwidth than Host-Staged RDMA (`D2H → Host MR → RoCEv2 → Host MR → H2D`).

## 5. Dual-Rail 800G Aggregate Scaling (`mlx5_1→mlx5_2` + `mlx5_3→mlx5_4`)

| Total Transfer | `p50` Latency | `p99` Latency | Aggregate Bandwidth | Line-Rate Efficiency (800G) |
| ---: | ---: | ---: | ---: | ---: |
| 2× 16 MiB (32 MiB) | 372.7 µs | 376.6 µs | 720.3 Gbps (83.85 GiB/s) | 90.0% |
| 2× 64 MiB (128 MiB) | 1,406.0 µs | 1,410.1 µs | 763.7 Gbps (88.91 GiB/s) | 95.5% |
| 2× 256 MiB (512 MiB) | 5,546.1 µs | 5,560.3 µs | **774.4 Gbps (90.15 GiB/s)** | **96.8%** |

## 6. Live VLM Visual KV Pool Proof (`Inkling-2-Mini`, GPU 1 → GPU 2)

`Inkling-2-Mini` (`native/inkling2/engine.cu` + `native/stage_cli/inkling2_stage.cpp`) registers its live `ipc_kv_slab_` and `ipc_rx_slab_` HBM3 buffers directly through `GdrRegisteredRegion` (`kv_gdr_init`, `kv_gdr_connect`, `kv_export_gdr`, `kv_import_gdr`).

Measured end-to-end across two independent `Inkling-2-Mini` engines on live H20 hardware (`GPU 1 / mlx5_1` → ToR Switch → `GPU 2 / mlx5_2`, 4-QP RoCEv2, `gid_index = 3`):

| Metric | Measured Result |
| --- | --- |
| Live 720p visual KV slab (`617` tokens) | `129.11 MiB` (`135,381,504` bytes) |
| `nvidia_peermem` refcnt lifecycle | `0 → 2 → 4 → 0` (clean teardown) |
| Node A GPU pack (`kv_export_gdr`) | `0.627 ms` |
| One-sided 4-QP `RDMA_READ` (`kv_import_gdr`) | **`2.775 ms`** (`390.3 Gbps` / `48.79 GB/s`, `97.6%` line rate) |
| Node B GPU unpack (`resident_tier`) | `0.425 ms` (`L1_GDR_RDMA`) |
| Total cross-GPU KV migration | **`3.83 ms`** (`96.6×` faster than `370 ms` vision + prefill) |
| Zero-pixel VQA parity on Node B | **`GDR-RDMA-774G-LIVE`** (bit-exact match with Node A) |

## 7. Disaggregated KV-Cache Transfer Results (Batched 61-Layer Scatter/Gather)

| Scenario | Payload | GDR WRITE `p50` (Gbps) | GDR READ `p50` (Gbps) |
| --- | ---: | ---: | ---: |
| DeepSeek-V4.1 1K ctx (61-layer MLA scatter) | 68.6 MiB | 1.49 ms (386.3) | 1.49 ms (387.1) |
| DeepSeek-V4.1 3K ctx (61-layer MLA scatter) | 205.9 MiB | 4.44 ms (388.6) | 4.43 ms (389.6) |
| DeepSeek-V4.1 16K ctx (61-layer MLA paged) | 1,098.0 MiB | 23.72 ms (388.3) | 23.65 ms (389.4) |
| DeepSeek-V4.1 64K ctx (61-layer MLA paged) | 4,392.0 MiB | 94.85 ms (388.4) | 94.58 ms (389.6) |
| DeepSeek-V4.1 128K ctx (61-layer MLA paged) | 8,784.0 MiB | 189.69 ms (388.5) | 189.13 ms (389.6) |
| Inkling-2-Mini 1-frame visual KV page | 256 KiB | 18.4 µs (114.2) | 17.7 µs (118.7) |
| Inkling-2-Mini 4-frame visual KV burst | 1.00 MiB | 34.4 µs (244.1) | 33.6 µs (249.9) |
| Inkling-2-Mini 16-frame visual KV window | 4.00 MiB | 98.8 µs (339.5) | 97.8 µs (343.3) |
| Inkling-2-Mini 64-frame visual KV pool | 16.00 MiB | 357.2 µs (375.8) | 355.1 µs (378.0) |

## 7. Engineering Recommendations for `ummInfer`

1. **Intra-node vs Cross-node boundary**: Keep **CUDA IPC / NVLink P2P** (`364.6 GiB/s`, `7.8–686 µs`) for same-node GPU-to-GPU KV sharing (e.g., `KvIpcSyncPool` between GPUs 1/2/3 on one host). Use **GPUDirect RDMA** (`45.5 GiB/s` per 400G rail, `90.15 GiB/s` dual-rail, up to `180+ GiB/s` quad-rail) whenever KV cache or visual tensors cross nodes.
2. **Prefill–Decode (PD) Disaggregation for DeepSeek-V4.1**: Register the pre-allocated 61-layer MLA KV pool once at startup via `GdrRegisteredRegion` (zero allocation on hot path), and pull KV slabs from Prefill → Decode using one-sided `rdma_read_batch_sync` across rail-aligned NICs (`4×400G` rail-parallel transfers a 128K MLA KV cache in **~48 ms** without touching Decode CPU or host DRAM).
3. **Cross-Node 60 FPS Full-Duplex Visual KV Sync (`Inkling-2-Mini`)**: At **17.7 µs per 256 KiB visual frame KV page** (0.11% of a 16.67 ms 60 FPS frame budget), a dedicated Vision/Prefill node can stream live visual KV updates to remote Decode/Reflex nodes with sub-100 µs jitter using `RDMA_WRITE_WITH_IMM` as the frame-ready doorbell.
4. **Build & Run Commands**:
   - Standalone H20 benchmark:
     ```bash
     nvcc -O3 -std=c++20 -arch=sm_90 -DUMMINFER_WITH_GDR_RDMA -Iinclude \
       tests/gdr_rdma_bench.cu src/relay/gdr_transport.cpp \
       -libverbs -lcudart -lpthread -o gdr_rdma_bench
     LD_LIBRARY_PATH=/usr/local/cuda/lib64 ./gdr_rdma_bench \
       --src-gpu 1 --src-nic mlx5_1 --dst-gpu 2 --dst-nic mlx5_2 --gid-index 3 --qps 4
     ```
   - Full `ummInfer` Linux build with GDR Relay enabled:
     ```bash
     zig build -Doptimize=ReleaseFast -Dcuda-prefix=/usr/local/cuda -Dgdr-rdma=true
     ```
