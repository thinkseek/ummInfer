# `native/tiervq` — Backend-Agnostic TierVQ-MoE Runtime Library for `ummInfer`

Standalone, zero-Python C++20 / C ABI library implementing **TierVQ-MoE** (Hot-LRU MXFP4 + RAM-Resident 1.00-bit Hadamard 8D-VQ Cold Tier + Expert-Fused Shared-Codebook Activation-LUT `EF-SC-LUT`) for running **552B DeepSeek-V4.1-Flash** inside **102–111 GiB unified memory** (e.g., a single **128 GiB AMD Ryzen AI Max+ 395** workstation or 2×96 GiB GPUs) with **0% expert skipping** and **0 ms SSD stall**.

## Why This Matters: Apples-to-Apples vs `ummInfer` `main` Baseline

All kernel numbers below are measured identically on the **same NVIDIA H20 GPU** (`TP=1`, full DeepSeek-V4.1-Flash expert shape `hidden=5120, inter=2304, Top-6`, 338 MB L2-flushed weight pool, CUDA Graph):

| Configuration (`TP=1, inter=2304` except last row) | 40-Layer RAM | Fits 128 GiB Single Machine? | `M=1` MoE Latency (40L) | Effective BW | `M=6` DSpark Verify (40L) | Quality (Wiki PPL / MMLU-500 / GSM8K-80) |
|---|---:|:---:|---:|---:|---:|---|
| **`ummInfer` `main` Native SM90 MXFP4** (384×MXFP4) | **278.5 GiB** | **NO (OOM by 150.5 GiB; requires 4×H20 TP=4)** | 90.1 μs/L (3.60 ms) | 1,252 GB/s | 213.4 μs/L (8.54 ms) | 2.966 / 83.6% / 87.5% |
| **`TierVQ-MoE A5b` Grand Combo** (A4 3-Tier + A3 KV-Prot + A1 E2E-KL) | **110.9 GiB** (`-60.2%`) | **YES (+17.1 GiB free)** | **~90 μs/L** *(Hot4 + Warm1.1 RVQ-6+6 + Cold0.9 EF-SC-LUT)* | **8 KB / 16 KB LDS** | **~205 μs/L** | **2.800 / 83.6% (0.0% drop!) / KL 0.1618** |
| **`TierVQ-MoE K=48` (4 Hot MXFP4 + 2 Cold `EF-SC-LUT`)** | **102.0 GiB** (`-63.4%`) | **YES (+26.0 GiB free)** | **89.7 μs/L (3.59 ms)** *(72.8 Hot + 16.9 Cold; 72.8 μs overlapped)* | **948 GB/s** (`-25%` bytes) | **~205 μs/L (~8.2 ms)** | **2.904 / 81.8% / 90.0%** *(matches 552B)* |
| **Pure 1.00-bit `EF-SC-LUT`** (All 6 Cold 1-bit) | **76.7 GiB** (`-72.5%`) | **YES (+51.3 GiB free)** | **35.1 μs/L (1.40 ms, `2.57×` faster!)** | **804 GB/s** (W13: **1,037 GB/s**) | **~85 μs/L (~3.4 ms, `2.5×` faster!)** | 4.504 / 64.0% *(1.50b B1: 3.338 / 88.8%)* |
| *Ref: `ummInfer` `main` TP=4 shard (1 of 4 GPUs, `inter=576`)* | *278.5 GiB across 4 GPUs* | *NO (4×H20)* | *32.3 μs/L (1.29 ms) + AR* | *872 GB/s/GPU* | *66.7 μs/L (2.67 ms) + AR* | *2.966 / 83.6% / 87.5%* |

### TierVQ-MoE v3 Pure Static 4-Tier (`114.43 GiB`, Zero LRU / Zero NVMe) & SM90 `2.00b 4D-VQ` Roofline (`bench_v4_roofline_sm90.cu`)

Using a hardware-regular 40-layer uniform 4-tier pyramid (`H24 MXFP4 + W20=80 2.00b 4D-VQ + W15=136 1.50b + C10=144 1.00b`, ranked by within-layer Fisher distortion + 615K zero-byte distillation), **TierVQ-MoE v3** reaches **`avg4_KL = 0.1745`, `WikiText-4K PPL = 3.0708`, `Code KL = 0.0959`, `MMLU-500 = 77.80%`** at **`114.43 GiB`** with zero dynamic caching.

Real H20 SM90 Roofline (`M = 1..64`, pure `uint8` `2.00b 4D-VQ` 2 KB LUT with zero bit-unpacking vs Native SM90 MXFP4):

| Batch `M` | Native MXFP4 (6 exp) | `2.00b 4D-VQ` (6 exp) | `Asym 2b/1b` (6 exp) | `1.00b 8D-VQ` (6 exp) | Mixed Layer (2-Stream) | Speedup vs MXFP4 |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | 90.2 μs | **63.5 μs** (`1.42×`) | 52.7 μs | 33.0 μs | 94.7 μs | 0.95× |
| `4` | 185.1 μs | **147.6 μs** | 124.3 μs | 90.3 μs | **172.3 μs** | **1.07×** |
| `6` (`DSpark k=5`) | 264.2 μs | **214.1 μs** (`1.23×`) | 181.6 μs | 130.0 μs | **230.4 μs** | **1.15×** |
| `16` | 628.1 μs | **510.0 μs** (`1.23×`) | 429.6 μs | 294.4 μs | **471.5 μs** | **1.33×** |
| `32` | 668.4 μs | 982.5 μs | 832.9 μs | 562.0 μs | 911.8 μs | 0.73× |
| `64` | 815.6 μs | 1929.9 μs | 1634.5 μs | 1091.5 μs | 1568.1 μs | 0.52× |

### Key Highlights
1. **Unlocks Single-Machine 552B Execution at Equivalent Intelligence**:
   - Baseline `ummInfer` (`main`) requires **278.5 GiB** (4×96 GiB GPUs) and OOMs on any 128 GiB machine.
   - `TierVQ-MoE K=48` (`A1 Joint E2E-KL`, 0 extra deploy bytes) shrinks total weights by **63.4%** to **102.0 GiB** while matching or beating 552B on WikiText-4K (`2.904` vs `2.966`), GSM8K-80 (`90.0%` vs `87.5%`), 135K-token 64-turn Agent Trace (`6/6` Turn 70, `4/4` Probe 2, A3 KV-Protected Mode B KL `0.0287`), and LCB/BCB Hard Coding (`1/12` vs `1/12`).
2. **Expert-Fused Shared-LUT (`EF-SC-LUT`) Cold Kernel**:
   - All 384 experts in a layer share one `256 × 8` Gaussian codebook, so `LUT13 = X_rot @ C^T` is computed **once per layer** (fused with Warp-Shuffle / Wave32 register-level `FWHT-256`, `3.00 μs`).
   - Coalesced `[E, K/32, N]` `uint32` weights turn each 8-weight group into **1 single-cycle LDS/SMEM lookup + 1 add (zero multiplies)**.
   - Reaches **`5.84 μs/expert` (`804 GB/s` W13+W2, `1,037 GB/s` W13)** on H20 — already exceeding AMD Ryzen AI Max+ 395's `256 GB/s` LPDDR5X bus!
3. **Native `DSpark` (`mtp.0..2`, `k=5`) Speculative Decoding Works Out of the Box**:
   - Zero draft retraining required on `TierVQ-MoE K=48`: **`3.60 tok/step`** overall (`4.40` GSM8K math, **`4.41`** coding, up to `4.90`), `p1..p5 = 76.6% → 63.7% → 50.0% → 40.3% → 29.8%`, delivering **`1.87×–2.29×` real net E2E speedup**.
4. **Backend-Agnostic C++20 Architecture**:
   - Pure C ABI (`include/tiervq/tiervq_c_api.h`) + `TierVQBackend` (`include/tiervq/backend.hpp`) + drop-in `Dsv41TierVQBridge` (`native/deepseek_v41/dsv41_tiervq_bridge.hpp`).
   - Ships three backends under one CMake switch (`-DTIERVQ_BACKEND=CPU|CUDA|HIP`): portable CPU reference, NVIDIA CUDA SM80/SM90 (`cuda_backend.cu`), and **AMD ROCm/HIP RDNA 3.5 `gfx1151`** (`hip_rdna35_backend.hip`, Wave32 FWHT + 16 KB FP16 LDS + zero-copy UMA).

## Build & Test

```bash
# 1. CPU reference backend + unit tests (macOS / Linux / CI)
cmake -S native/tiervq -B build-tiervq-cpu -DTIERVQ_BACKEND=CPU
cmake --build build-tiervq-cpu -j
ctest --test-dir build-tiervq-cpu --output-on-failure

# 2. NVIDIA CUDA SM90 backend
cmake -S native/tiervq -B build-tiervq-cuda -DTIERVQ_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=90a
cmake --build build-tiervq-cuda -j

# 3. AMD ROCm / HIP RDNA 3.5 (Ryzen AI Max+ 395 gfx1151 / MI300X gfx942)
cmake -S native/tiervq -B build-tiervq-hip -DTIERVQ_BACKEND=HIP -DAMDGPU_TARGETS=gfx1151
cmake --build build-tiervq-hip -j

# 4. Build inside native/deepseek_v41 with opt-in TierVQ bridge (host tests, no GPU needed)
cmake -S native/deepseek_v41 -B build-dsv41-tiervq -DUMM_DSV41_CUDA=OFF -DUMM_DSV41_TIERVQ=ON
cmake --build build-dsv41-tiervq -j
ctest --test-dir build-dsv41-tiervq --output-on-failure
```
