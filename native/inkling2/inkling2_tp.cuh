// SPDX-License-Identifier: Apache-2.0
//
// Inkling-2-Mini NVSwitch tensor-parallel primitives (SM90/Hopper).
//
// Lean, zero-NCCL, header-only P2P building blocks for TP=2/TP=4:
//   - NvSwitchP2pGroup: peer access, symmetric mailbox / staging / control.
//   - launch_p2p_allreduce_bf16: one-shot sys-scope P2P all-reduce, FP32
//     accumulation, single CTA, CUDA-graph safe via a device launch epoch.
//   - launch_sharded_markov_7step_tp: vocabulary-sharded 7-step Markov head.
//     Each rank owns a contiguous [v0, v1) slice of w_fold. The per-vocab
//     dot math reproduces native/inkling2/inkling2_kernels.cu exactly (same
//     lane split, shuffle order and BF16 rounding points), so draft ids are
//     bit-identical to the TP=1 chain. Cross-rank argmax is a 64-bit
//     order-preserving (score, global_id) key exchanged through P2P mailboxes.
//
// Protocol: every launch owns a monotonic epoch tag; parity selects one of
// two mailbox/staging slots. A kernel waits for the current tag from every
// peer before reading, and stream ordering plus the one-launch rendezvous lag
// make same-parity slot reuse safe (a peer still reading generation E is done
// before generation E+2 rewrites that slot). All waits use acquire/release
// sys-scope PTX over NVLink/NVSwitch.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace umminfer::tp {

using bf16 = __nv_bfloat16;

constexpr int kMaxWorld = 4;       // TP=2 or TP=4 on the assigned GPUs
constexpr int kMarkovH = 2304;
constexpr int kMarkovSteps = 7;
constexpr int kArMaxElems = 8 * kMarkovH;  // m <= 8, H = 2304
constexpr int kIdBits = 18;               // V = 200058 < 2^18
constexpr uint32_t kIdMask = (1u << kIdBits) - 1u;

#define TP_CK(x)                                                              \
  do {                                                                        \
    cudaError_t tp_e__ = (x);                                                 \
    if (tp_e__ != cudaSuccess) {                                              \
      std::printf("TP CUDA error %s @%d\n", cudaGetErrorString(tp_e__),       \
                  __LINE__);                                                  \
      std::abort();                                                           \
    }                                                                         \
  } while (0)

// ---- sys-scope P2P atomics / fences ---------------------------------------

__device__ __forceinline__ uint32_t tp_ld_acq_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tp_st_rel_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;"
               : : "l"(p), "r"(v) : "memory");
}

// Device-scope acquire/release for the intra-GPU grid barrier (cheaper than
// the sys-scope variants used for the cross-rank mailbox).
__device__ __forceinline__ uint32_t tp_ld_acq_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tp_st_rel_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;"
               : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ float tp_b2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 tp_f2b(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float tp_warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ uint64_t tp_shfl_xor_u64(uint64_t v, int off) {
  uint32_t lo = static_cast<uint32_t>(v);
  uint32_t hi = static_cast<uint32_t>(v >> 32);
  lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
  hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

// Order-preserving f32 bits -> unsigned sort key; low kIdBits hold the
// inverted global id so ties prefer the smaller id (torch.argmax order).
__device__ __forceinline__ uint64_t tp_candidate_key(float score, int gid) {
  const uint32_t b = __float_as_uint(score);
  const uint32_t ord = (b & 0x80000000u) ? (b ^ 0xFFFFFFFFu)
                                         : (b | 0x80000000u);
  return (static_cast<uint64_t>(ord) << kIdBits) |
         static_cast<uint64_t>(kIdMask - static_cast<uint32_t>(gid));
}

__device__ __forceinline__ int tp_key_id(uint64_t key) {
  return static_cast<int>(kIdMask - static_cast<uint32_t>(key & kIdMask));
}

// ---- symmetric per-rank resources -----------------------------------------

struct TpMailbox {
  uint64_t key[2][kMarkovSteps][kMaxWorld];  // [parity][step][source rank]
  uint32_t tag[2][kMarkovSteps][kMaxWorld];
  uint64_t arg_key[2][8][kMaxWorld];         // LM-head argmax [parity][mi][rank]
  uint32_t arg_tag[2][8][kMaxWorld];
  uint64_t df_topk[2][7][kMaxWorld][16];     // DFlash2 local top-16 [parity][pos][rank][k]
  uint32_t df_tag[2][kMaxWorld];             // DFlash2 release-acquire epoch tag
};

struct TpArBuf {
  bf16 bf[2][kArMaxElems];
  float f32[2][kArMaxElems];
  uint32_t lamport[3][kMaxWorld][kArMaxElems];     // FP32 bit-pattern, sentinel=0x80000000 (-0.0f)
  uint32_t df_lamport[5][kMaxWorld][kArMaxElems];  // DFlash2 5-slot Lamport (10 calls/round -> 10 % 5 == 0)
};

struct TpCtl {
  uint32_t mk_seq;   // Markov launch epoch (advanced once per kernel chain)
  uint32_t ar_seq;   // all-reduce launch epoch (bf16/prefill)
  uint32_t arg_seq;  // LM-head argmax exchange epoch
  uint32_t df_seq;   // DFlash2 top-16 exchange epoch
  uint32_t ar_tag[2];
  int lam_m[3];      // dirty token count [0..8] per Lamport generation
  int ar_bar[2];     // sense-reversing grid barrier for prefill/bf16 all-reduce
  uint32_t gbar_cnt;   // persistent-chain co-resident grid barrier count
  uint32_t gbar_sense; // persistent-chain barrier sense bit
};

__global__ void tp_lamport_init_kernel(uint32_t* buf, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) buf[i] = 0x80000000u;  // FP32 -0.0f sentinel
}

struct TpRankRes {
  TpMailbox* mbox;
  TpArBuf* ar;
  TpCtl* ctl;
  float* raw;      // per-row fp32 dot accumulator for the split scalar phase
  uint64_t* pk;    // per-CTA candidate key
};

// One process owns all ranks (logical devices 0..world-1 under
// CUDA_VISIBLE_DEVICES). Device pointers are UVA and valid on every peer
// after cudaDeviceEnablePeerAccess.
struct NvSwitchP2pGroup {
  int world = 0;
  int dev_id[kMaxWorld] = {0, 1, 2, 3};
  TpRankRes hres[kMaxWorld];
  TpRankRes* dres[kMaxWorld] = {};  // device copy of hres per rank

  void init(const std::vector<int>& gpus) {
    const int w = static_cast<int>(gpus.size());
    if (w < 1 || w > kMaxWorld) {
      std::printf("TP: unsupported world size %d\n", w);
      std::abort();
    }
    world = w;
    for (int r = 0; r < w; ++r) dev_id[r] = gpus[r];
    for (int r = 0; r < w; ++r) {
      TP_CK(cudaSetDevice(dev_id[r]));
      for (int q = 0; q < w; ++q) {
        if (q == r) continue;
        int can = 0;
        TP_CK(cudaDeviceCanAccessPeer(&can, dev_id[r], dev_id[q]));
        if (!can) {
          std::printf("TP: peer access %d->%d unavailable\n", dev_id[r],
                      dev_id[q]);
          std::abort();
        }
        cudaError_t e = cudaDeviceEnablePeerAccess(dev_id[q], 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled)
          TP_CK(e);
      }
    }
    // Allocate every rank's resources first: the device pointer table copies
    // the whole hres array, so all entries must be populated before any copy.
    for (int r = 0; r < w; ++r) {
      TP_CK(cudaSetDevice(dev_id[r]));
      TP_CK(cudaMalloc(&hres[r].mbox, sizeof(TpMailbox)));
      TP_CK(cudaMalloc(&hres[r].ar, sizeof(TpArBuf)));
      TP_CK(cudaMalloc(&hres[r].ctl, sizeof(TpCtl)));
      TP_CK(cudaMalloc(&hres[r].raw, 200064 * sizeof(float)));
      TP_CK(cudaMalloc(&hres[r].pk, 4096 * sizeof(uint64_t)));
      TP_CK(cudaMemset(hres[r].mbox, 0, sizeof(TpMailbox)));
      TP_CK(cudaMemset(hres[r].ar, 0, sizeof(TpArBuf)));
      TP_CK(cudaMemset(hres[r].ctl, 0, sizeof(TpCtl)));
      constexpr size_t kLamElems =
          static_cast<size_t>(3) * kMaxWorld * kArMaxElems;
      tp_lamport_init_kernel<<<(kLamElems + 255) / 256, 256>>>(
          &hres[r].ar->lamport[0][0][0], kLamElems);
      constexpr size_t kDfLamElems =
          static_cast<size_t>(5) * kMaxWorld * kArMaxElems;
      tp_lamport_init_kernel<<<(kDfLamElems + 255) / 256, 256>>>(
          &hres[r].ar->df_lamport[0][0][0], kDfLamElems);
      TP_CK(cudaDeviceSynchronize());
    }
    for (int r = 0; r < w; ++r) {
      TP_CK(cudaSetDevice(dev_id[r]));
      TP_CK(cudaMalloc(&dres[r], sizeof(TpRankRes) * w));
      TP_CK(cudaMemcpy(dres[r], hres, sizeof(TpRankRes) * w,
                       cudaMemcpyHostToDevice));
    }
  }

  void init(int w) {
    std::vector<int> gpus(w);
    for (int r = 0; r < w; ++r) gpus[r] = r;
    init(gpus);
  }

  void destroy() {
    for (int r = 0; r < world; ++r) {
      cudaSetDevice(dev_id[r]);
      cudaFree(hres[r].mbox);
      cudaFree(hres[r].ar);
      cudaFree(hres[r].ctl);
      cudaFree(hres[r].raw);
      cudaFree(hres[r].pk);
      cudaFree(dres[r]);
    }
    world = 0;
  }

  void sync_all() const {
    for (int r = 0; r < world; ++r) {
      cudaSetDevice(dev_id[r]);
      cudaDeviceSynchronize();
    }
  }
};

// ---- one-shot P2P all-reduce ----------------------------------------------
//
// Arrival-counter rendezvous instead of a grid spin barrier: every block
// copies its strided chunk, arrives on a per-parity counter, and the last
// arriver publishes the epoch tag with a sys-scope release. Every block then
// waits for all peer tags and reduces its chunk. 16 blocks x 256 threads with
// 8-wide BF16 vectors give the remote NVLink reads enough memory-level
// parallelism; the tag-only cross-rank floor is ~3.7 us on H20 NVSwitch.

constexpr int kArThreads = 256;
constexpr int kArBlocks = 16;  // co-resident; many SMs hide P2P read latency

__global__ void tp_allreduce_kernel(const TpRankRes* __restrict__ res,
                                    int world, int rank, const void* in,
                                    void* out, int n,
                                    unsigned long long* clock_min) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int B = gridDim.x;
  TpCtl* ctl = res[rank].ctl;
  __shared__ uint32_t s_tag, s_par;
  uint64_t t0 = 0;
  if (tid == 0) {
    const uint32_t seq = ctl->ar_seq;
    s_tag = seq + 1u;
    s_par = seq & 1u;
    if (bid == 0 && clock_min != nullptr) t0 = clock64();
  }
  __syncthreads();
  const uint32_t tag = s_tag;
  const uint32_t par = s_par;
  const int stride = B * kArThreads;

  {
    const uint4* x = reinterpret_cast<const uint4*>(in);
    uint4* dst = reinterpret_cast<uint4*>(res[rank].ar->bf[par]);
    const int n8 = n >> 3;
    for (int i = bid * kArThreads + tid; i < n8; i += stride) dst[i] = x[i];
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence_system();
    const int old = atomicAdd(&ctl->ar_bar[par], 1);
    if (old == B - 1) {
      __threadfence_system();
      tp_st_rel_sys_u32(&ctl->ar_tag[par], tag);
      atomicExch(&ctl->ar_bar[par], 0);
    }
  }
  if (tid == 0) {
    for (int q = 0; q < world; ++q) {
      const uint32_t* t = &res[q].ctl->ar_tag[par];
      while (tp_ld_acq_sys_u32(t) != tag) {
      }
    }
  }
  __syncthreads();

  {
    const int n8 = n >> 3;
    const uint4* bp[4];
    for (int q = 0; q < world; ++q)
      bp[q] = reinterpret_cast<const uint4*>(res[q].ar->bf[par]);
    uint4* o = reinterpret_cast<uint4*>(out);
    for (int i = bid * kArThreads + tid; i < n8; i += stride) {
      float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int q = 0; q < world; ++q) {
        uint4 v = bp[q][i];
        const __nv_bfloat162* p =
            reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]);
        float2 f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]);
        float2 f3 = __bfloat1622float2(p[3]);
        a[0] += f0.x; a[1] += f0.y; a[2] += f1.x; a[3] += f1.y;
        a[4] += f2.x; a[5] += f2.y; a[6] += f3.x; a[7] += f3.y;
      }
      uint4 pack;
      bf16* ob = reinterpret_cast<bf16*>(&pack);
#pragma unroll
      for (int k = 0; k < 8; ++k) ob[k] = tp_f2b(a[k]);
      o[i] = pack;
    }
  }
  if (bid == 0 && tid == 0) {
    ctl->ar_seq = tag;
    if (clock_min != nullptr) {
      const uint64_t dt = clock64() - t0;
      atomicMin(clock_min, static_cast<unsigned long long>(dt));
    }
  }
}

inline void launch_p2p_allreduce_bf16(const NvSwitchP2pGroup& g, int rank,
                                      const bf16* in, bf16* out, int n,
                                      cudaStream_t st,
                                      unsigned long long* clock_min = nullptr) {
  TP_CK(cudaSetDevice(g.dev_id[rank]));
  tp_allreduce_kernel<<<kArBlocks, kArThreads, 0, st>>>(
      g.dres[rank], g.world, rank, in, out, n, clock_min);
}

// Wave 135 Big Move #1 (SuperInfer lamport_sum.cu / mnnvl_lamport.cuh):
// Zero-barrier, zero-fence, zero-atomic, zero-SMEM Data-as-Flag 3-Buffer
// Lamport NVSwitch PUSH All-Reduce + static_sconv4 + residual!
// Grid: 18 CTAs x 32 threads (576 threads total, 1 float4 = 4 contiguous
// channels per thread -> 2304 exact, 100% coalesced 512B NVSwitch transactions).
// Every thread sanitizes -0.0f -> +0.0f, pushes float4 to the W-1 remote peers'
// lamport[cur][rank], clears its own local lamport[prev][q!=rank] back to
// 0x80000000u while NVSwitch is in flight, and immediately polls its own local
// lamport[cur][q!=rank] via ld.volatile.global.v4.u32 until ready!
__device__ __forceinline__ uint32_t tp_lamport_sanitize_f32(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u == 0x80000000u) ? 0u : u;
}

__device__ __forceinline__ uint4 tp_ld_volatile_u4(const uint4* p) {
  uint4 x;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
               : "l"(p));
  return x;
}

__device__ __forceinline__ bool tp_u4_has_negzero(uint4 x) {
  return (x.x == 0x80000000u) | (x.y == 0x80000000u) |
         (x.z == 0x80000000u) | (x.w == 0x80000000u);
}

__global__ void tp_allreduce_sconv_res_f32_kernel(
    const TpRankRes* __restrict__ res, int world, int rank,
    const float* __restrict__ in_partial, bool in_is_topk8,
    const bf16* __restrict__ sconv_w, float* __restrict__ conv_state,
    float* __restrict__ conv_snap, bf16* __restrict__ h_cur,
    float* __restrict__ residual_f32, bf16* __restrict__ bs_dst, int m,
    int mode, int lam_slot) {
  constexpr int kH = 2304;
  constexpr int kVecsPerTok = kH / 4;  // 576
  const int v_idx = blockIdx.x * 32 + threadIdx.x;  // 0..575
  const int c0 = v_idx * 4;
  const int cur = lam_slot;
  const int prev = (lam_slot == 0) ? 2 : (lam_slot - 1);
  TpCtl* ctl = res[rank].ctl;
  const int prev_m = ctl->lam_m[prev];

  // 0. Preload sconv weights & state while producer drains via Hopper PDL!
  float w0[4], w1[4], w2[4], w3[4];
  float s0[4], s1[4], s2[4], s3[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = c0 + k;
    w0[k] = tp_b2f(sconv_w[c * 4 + 0]);
    w1[k] = tp_b2f(sconv_w[c * 4 + 1]);
    w2[k] = tp_b2f(sconv_w[c * 4 + 2]);
    w3[k] = tp_b2f(sconv_w[c * 4 + 3]);
    s0[k] = conv_state[c * 4 + 0];
    s1[k] = conv_state[c * 4 + 1];
    s2[k] = conv_state[c * 4 + 2];
    s3[k] = conv_state[c * 4 + 3];
  }
  const float inv_sqrt5 = rsqrtf(5.0f);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  // 1. Load local partial in coalesced float4s, sanitize -0.0f, and PUSH
  //    immediately to the W-1 remote peers' lamport[cur][rank].
  uint4* peer_dst[kMaxWorld];
#pragma unroll
  for (int q = 0; q < kMaxWorld; ++q) {
    peer_dst[q] =
        (q < world && q != rank)
            ? reinterpret_cast<uint4*>(res[q].ar->lamport[cur][rank])
            : nullptr;
  }

  float4 my_v[8];
  const float4* inp4 = reinterpret_cast<const float4*>(in_partial);
  for (int t = 0; t < m; ++t) {
    float4 fv;
    if (!in_is_topk8) {
      fv = inp4[t * kVecsPerTok + v_idx];
    } else {
      const size_t base = static_cast<size_t>(t) * 8u * kVecsPerTok + v_idx;
      fv = inp4[base];
#pragma unroll
      for (int k = 1; k < 8; ++k) {
        const float4 p = inp4[base + static_cast<size_t>(k) * kVecsPerTok];
        fv.x += p.x;
        fv.y += p.y;
        fv.z += p.z;
        fv.w += p.w;
      }
    }
    my_v[t] = fv;
    const uint4 uv = make_uint4(
        tp_lamport_sanitize_f32(fv.x), tp_lamport_sanitize_f32(fv.y),
        tp_lamport_sanitize_f32(fv.z), tp_lamport_sanitize_f32(fv.w));
    const int v_off = t * kVecsPerTok + v_idx;
#pragma unroll
    for (int q = 0; q < kMaxWorld; ++q) {
      if (q < world && q != rank) peer_dst[q][v_off] = uv;
    }
  }

  // 2. Clear previous Lamport slot while remote NVSwitch pushes are in flight!
  const uint4 sent4 =
      make_uint4(0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
  if (prev_m > 0) {
    for (int q = 0; q < world; ++q) {
      if (q == rank) continue;
      uint4* lp = reinterpret_cast<uint4*>(res[rank].ar->lamport[prev][q]);
      for (int t = 0; t < prev_m; ++t) {
        lp[t * kVecsPerTok + v_idx] = sent4;
      }
    }
  }
  if (v_idx == 0) ctl->lam_m[cur] = m;

  const uint4* local_cur[kMaxWorld];
#pragma unroll
  for (int q = 0; q < kMaxWorld; ++q) {
    local_cur[q] =
        (q < world && q != rank)
            ? reinterpret_cast<const uint4*>(res[rank].ar->lamport[cur][q])
            : nullptr;
  }

  // 4. Data-as-Flag poll per token t: reduce the instant our 4 channels arrive!
  for (int t = 0; t < m; ++t) {
    const int v_off = t * kVecsPerTok + v_idx;
    float4 pv[kMaxWorld];
#pragma unroll
    for (int q = 0; q < kMaxWorld; ++q) {
      if (q >= world) continue;
      if (q == rank) {
        pv[q] = my_v[t];
      } else {
        uint4 raw = tp_ld_volatile_u4(local_cur[q] + v_off);
        while (tp_u4_has_negzero(raw)) {
          raw = tp_ld_volatile_u4(local_cur[q] + v_off);
        }
        pv[q] = make_float4(__uint_as_float(raw.x), __uint_as_float(raw.y),
                            __uint_as_float(raw.z), __uint_as_float(raw.w));
      }
    }

    float sum[4] = {pv[0].x + pv[1].x, pv[0].y + pv[1].y, pv[0].z + pv[1].z,
                    pv[0].w + pv[1].w};
    if (world == 4) {
      sum[0] += (pv[2].x + pv[3].x);
      sum[1] += (pv[2].y + pv[3].y);
      sum[2] += (pv[2].z + pv[3].z);
      sum[3] += (pv[2].w + pv[3].w);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int off = t * kH + c0 + k;
      const float cur_v = tp_b2f(tp_f2b(sum[k]));
      const float conv = w0[k] * s1[k] + w1[k] * s2[k] + w2[k] * s3[k] +
                         w3[k] * cur_v;
      const float sc = tp_b2f(tp_f2b((conv + cur_v) * inv_sqrt5));
      s0[k] = s1[k];
      s1[k] = s2[k];
      s2[k] = s3[k];
      s3[k] = cur_v;
      if (conv_snap != nullptr) {
        float* sp = conv_snap + static_cast<size_t>(off) * 4;
        sp[0] = s0[k];
        sp[1] = s1[k];
        sp[2] = s2[k];
        sp[3] = s3[k];
      }
      if (mode == 0) {
        const bf16 hv = h_cur[off];
        if (bs_dst != nullptr) {
          bs_dst[off] = hv;
          residual_f32[off] = sc;
        } else {
          residual_f32[off] = tp_b2f(hv) + sc;
        }
      } else {
        h_cur[off] = tp_f2b(residual_f32[off] + sc);
      }
    }
  }

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = c0 + k;
    conv_state[c * 4 + 0] = s0[k];
    conv_state[c * 4 + 1] = s1[k];
    conv_state[c * 4 + 2] = s2[k];
    conv_state[c * 4 + 3] = s3[k];
  }
}

// 72-CTA NVSwitch-Saturating Data-as-Flag Lamport All-Reduce + sconv4 +
// residual + Hopper PDL for 2 <= m <= 8:
//   72 CTAs (92% of H20's 78 SMs!) x round_up_32(8*m) threads:
//   8 contiguous float4s (128B NVSwitch sector) x m tokens in parallel!
__global__ void tp_allreduce_sconv_res_f32_m8_kernel(
    const TpRankRes* __restrict__ res, int world, int rank,
    const float* __restrict__ in_partial, bool in_is_topk8,
    const bf16* __restrict__ sconv_w, float* __restrict__ conv_state,
    float* __restrict__ conv_snap, bf16* __restrict__ h_cur,
    float* __restrict__ residual_f32, bf16* __restrict__ bs_dst, int m,
    int mode, int lam_slot) {
  constexpr int kH = 2304;
  constexpr int kVecsPerTok = kH / 4;  // 576 = 72 CTAs * 8 float4s/CTA
  const int t = threadIdx.x >> 3;      // 0..m-1
  const int lane8 = threadIdx.x & 7;   // 0..7
  const int v_idx = blockIdx.x * 8 + lane8;  // 0..575
  const int cur = lam_slot;
  const int prev = (lam_slot == 0) ? 2 : (lam_slot - 1);
  TpCtl* ctl = res[rank].ctl;
  const int prev_m = ctl->lam_m[prev];

  // 0. Preload sconv weights & state while producer drains via Hopper PDL!
  float w0[4], w1[4], w2[4], w3[4];
  float s0[4], s1[4], s2[4], s3[4];
  if (t == 0) {
    const int c0 = v_idx * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = c0 + k;
      w0[k] = tp_b2f(sconv_w[c * 4 + 0]);
      w1[k] = tp_b2f(sconv_w[c * 4 + 1]);
      w2[k] = tp_b2f(sconv_w[c * 4 + 2]);
      w3[k] = tp_b2f(sconv_w[c * 4 + 3]);
      s0[k] = conv_state[c * 4 + 0];
      s1[k] = conv_state[c * 4 + 1];
      s2[k] = conv_state[c * 4 + 2];
      s3[k] = conv_state[c * 4 + 3];
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif

  __shared__ float4 s_cur[8][8];
  if (t < m) {
    const float4* inp4 = reinterpret_cast<const float4*>(in_partial);
    float4 fv;
    if (!in_is_topk8) {
      fv = inp4[t * kVecsPerTok + v_idx];
    } else {
      const size_t base = static_cast<size_t>(t) * 8u * kVecsPerTok + v_idx;
      fv = inp4[base];
#pragma unroll
      for (int k = 1; k < 8; ++k) {
        const float4 p = inp4[base + static_cast<size_t>(k) * kVecsPerTok];
        fv.x += p.x;
        fv.y += p.y;
        fv.z += p.z;
        fv.w += p.w;
      }
    }
    const uint4 uv = make_uint4(
        tp_lamport_sanitize_f32(fv.x), tp_lamport_sanitize_f32(fv.y),
        tp_lamport_sanitize_f32(fv.z), tp_lamport_sanitize_f32(fv.w));
    const int v_off = t * kVecsPerTok + v_idx;
#pragma unroll
    for (int q = 0; q < kMaxWorld; ++q) {
      if (q < world && q != rank) {
        reinterpret_cast<uint4*>(res[q].ar->lamport[cur][rank])[v_off] = uv;
      }
    }

    // Clear prev Lamport slot while NVSwitch pushes are in flight!
    const uint4 sent4 =
        make_uint4(0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
    if (prev_m > 0) {
      for (int pt = t; pt < prev_m; pt += m) {
        const int p_off = pt * kVecsPerTok + v_idx;
#pragma unroll
        for (int q = 0; q < kMaxWorld; ++q) {
          if (q < world && q != rank) {
            reinterpret_cast<uint4*>(res[rank].ar->lamport[prev][q])[p_off] =
                sent4;
          }
        }
      }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) ctl->lam_m[cur] = m;

    float4 pv[kMaxWorld];
#pragma unroll
    for (int q = 0; q < kMaxWorld; ++q) {
      if (q >= world) continue;
      if (q == rank) {
        pv[q] = fv;
      } else {
        const uint4* lp =
            reinterpret_cast<const uint4*>(res[rank].ar->lamport[cur][q]) +
            v_off;
        uint4 raw = tp_ld_volatile_u4(lp);
        while (tp_u4_has_negzero(raw)) {
          raw = tp_ld_volatile_u4(lp);
        }
        pv[q] = make_float4(__uint_as_float(raw.x), __uint_as_float(raw.y),
                            __uint_as_float(raw.z), __uint_as_float(raw.w));
      }
    }

    float4 sum4;
    sum4.x = pv[0].x + pv[1].x;
    sum4.y = pv[0].y + pv[1].y;
    sum4.z = pv[0].z + pv[1].z;
    sum4.w = pv[0].w + pv[1].w;
    if (world == 4) {
      sum4.x += (pv[2].x + pv[3].x);
      sum4.y += (pv[2].y + pv[3].y);
      sum4.z += (pv[2].z + pv[3].z);
      sum4.w += (pv[2].w + pv[3].w);
    }

    s_cur[t][lane8] = make_float4(tp_b2f(tp_f2b(sum4.x)), tp_b2f(tp_f2b(sum4.y)),
                                  tp_b2f(tp_f2b(sum4.z)), tp_b2f(tp_f2b(sum4.w)));
  }
  __syncthreads();

  if (t == 0) {
    const int c0 = v_idx * 4;
    const float inv_sqrt5 = rsqrtf(5.0f);
    for (int ti = 0; ti < m; ++ti) {
      const float4 cv = s_cur[ti][lane8];
      const float cur_a[4] = {cv.x, cv.y, cv.z, cv.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int off = ti * kH + c0 + k;
        const float cur_v = cur_a[k];
        const float conv =
            w0[k] * s1[k] + w1[k] * s2[k] + w2[k] * s3[k] + w3[k] * cur_v;
        const float sc = tp_b2f(tp_f2b((conv + cur_v) * inv_sqrt5));
        s0[k] = s1[k];
        s1[k] = s2[k];
        s2[k] = s3[k];
        s3[k] = cur_v;
        if (conv_snap != nullptr) {
          float* sp = conv_snap + static_cast<size_t>(off) * 4;
          sp[0] = s0[k];
          sp[1] = s1[k];
          sp[2] = s2[k];
          sp[3] = s3[k];
        }
        if (mode == 0) {
          const bf16 hv = h_cur[off];
          if (bs_dst != nullptr) {
            bs_dst[off] = hv;
            residual_f32[off] = sc;
          } else {
            residual_f32[off] = tp_b2f(hv) + sc;
          }
        } else {
          h_cur[off] = tp_f2b(residual_f32[off] + sc);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = c0 + k;
      conv_state[c * 4 + 0] = s0[k];
      conv_state[c * 4 + 1] = s1[k];
      conv_state[c * 4 + 2] = s2[k];
      conv_state[c * 4 + 3] = s3[k];
    }
  }
}

inline void launch_p2p_allreduce_sconv_res_f32(
    const NvSwitchP2pGroup& g, int rank, const float* in_partial,
    bool in_is_topk8, const bf16* sconv_w, float* conv_state, float* conv_snap,
    bf16* h_cur, float* residual_f32, bf16* bs_dst, int m, int mode,
    int lam_slot, cudaStream_t st) {
  TP_CK(cudaSetDevice(g.dev_id[rank]));
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (m == 1) {
    cfg.gridDim = dim3(18, 1, 1);
    cfg.blockDim = dim3(32, 1, 1);
    cudaLaunchKernelEx(&cfg, tp_allreduce_sconv_res_f32_kernel, g.dres[rank],
                       g.world, rank, in_partial, in_is_topk8, sconv_w,
                       conv_state, conv_snap, h_cur, residual_f32, bs_dst, 1,
                       mode, lam_slot);
    return;
  }
  const int threads = ((8 * m + 31) / 32) * 32;
  cfg.gridDim = dim3(72, 1, 1);
  cfg.blockDim = dim3(threads, 1, 1);
  cudaLaunchKernelEx(&cfg, tp_allreduce_sconv_res_f32_m8_kernel, g.dres[rank],
                     g.world, rank, in_partial, in_is_topk8, sconv_w,
                     conv_state, conv_snap, h_cur, residual_f32, bs_dst, m,
                     mode, lam_slot);
}

// General FP32->BF16 P2P all-reduce for prefill (n <= kArMaxElems per chunk).
__global__ void tp_allreduce_f32_to_bf16_kernel(
    const TpRankRes* __restrict__ res, int world, int rank,
    const float* __restrict__ in, bf16* __restrict__ out, int n) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int B = gridDim.x;
  TpCtl* ctl = res[rank].ctl;
  __shared__ uint32_t s_tag, s_par;
  if (tid == 0) {
    const uint32_t seq = ctl->ar_seq;
    s_tag = seq + 1u;
    s_par = seq & 1u;
  }
  __syncthreads();
  const uint32_t tag = s_tag;
  const uint32_t par = s_par;
  const int stride = B * kArThreads;

  float* dst = res[rank].ar->f32[par];
  for (int i = bid * kArThreads + tid; i < n; i += stride) dst[i] = in[i];
  __syncthreads();

  if (tid == 0) {
    __threadfence_system();
    const int old = atomicAdd(&ctl->ar_bar[par], 1);
    if (old == B - 1) {
      atomicExch(&ctl->ar_bar[par], 0);
      ctl->ar_seq = tag;
      __threadfence_system();
      tp_st_rel_sys_u32(&ctl->ar_tag[par], tag);
    }
    for (int q = 0; q < world; ++q) {
      const uint32_t* t = &res[q].ctl->ar_tag[par];
      while (tp_ld_acq_sys_u32(t) != tag) {
      }
    }
  }
  __syncthreads();

  const float* peers[kMaxWorld];
  for (int q = 0; q < world; ++q) peers[q] = res[q].ar->f32[par];
  for (int i = bid * kArThreads + tid; i < n; i += stride) {
    float s = 0.0f;
#pragma unroll
    for (int q = 0; q < kMaxWorld; ++q) {
      if (q < world) s += peers[q][i];
    }
    out[i] = tp_f2b(s);
  }
}

inline void launch_p2p_allreduce_f32_to_bf16_any(
    const NvSwitchP2pGroup& g, int rank, const float* in, bf16* out, int n,
    cudaStream_t st) {
  TP_CK(cudaSetDevice(g.dev_id[rank]));
  for (int off = 0; off < n; off += kArMaxElems) {
    const int chunk = (n - off < kArMaxElems) ? (n - off) : kArMaxElems;
    tp_allreduce_f32_to_bf16_kernel<<<kArBlocks, kArThreads, 0, st>>>(
        g.dres[rank], g.world, rank, in + off, out + off, chunk);
  }
}

// Wave 134: Cross-rank global argmax exchange for vocab-sharded LM head
// (m in 1..8). Single CTA (256 threads) loops mi=0..m-1 with zero inter-block
// races, exchanging 64-bit order-preserving keys via dedicated arg_key/arg_tag
// mailbox slots in ~4 us and writing identical global d_argmax[0..m-1].
__global__ void tp_argmax_exchange_kernel(
    const TpRankRes* __restrict__ res, int world, int rank,
    const float* __restrict__ partial_val, const int* __restrict__ partial_idx,
    int nblocks, int v0, int m, int* __restrict__ d_argmax) {
  const int tid = threadIdx.x;  // 0..255
  TpCtl* ctl = res[rank].ctl;
  __shared__ uint32_t s_tag, s_par;
  if (tid == 0) {
    const uint32_t seq = ctl->arg_seq;
    s_tag = seq + 1u;
    s_par = seq & 1u;
  }
  __syncthreads();
  const uint32_t tag = s_tag;
  const uint32_t par = s_par;

  __shared__ uint64_t sw[8];
  for (int mi = 0; mi < m; ++mi) {
    const float* pv = partial_val + static_cast<size_t>(mi) * nblocks;
    const int* pi = partial_idx + static_cast<size_t>(mi) * nblocks;
    uint64_t best = 0ull;
    for (int i = tid; i < nblocks; i += blockDim.x) {
      const int gid = v0 + pi[i];
      const uint64_t k = tp_candidate_key(pv[i], gid);
      if (k > best) best = k;
    }
    for (int off = 16; off > 0; off >>= 1) {
      const uint64_t o = tp_shfl_xor_u64(best, off);
      if (o > best) best = o;
    }
    if ((tid & 31) == 0) sw[tid >> 5] = best;
    __syncthreads();
    if (tid < 32) {
      uint64_t wv = (tid < 8) ? sw[tid] : 0ull;
      for (int off = 4; off > 0; off >>= 1) {
        const uint64_t o = tp_shfl_xor_u64(wv, off);
        if (o > wv) wv = o;
      }
      if (tid == 0) sw[0] = wv;
    }
    __syncthreads();

    uint64_t found = 0ull;
    if (tid < world) {
      const int q = tid;
      TpMailbox* mb = res[q].mbox;
      mb->arg_key[par][mi][rank] = sw[0];
      tp_st_rel_sys_u32(&mb->arg_tag[par][mi][rank], tag);
      const uint32_t* tt = &res[rank].mbox->arg_tag[par][mi][q];
      while (tp_ld_acq_sys_u32(tt) != tag) {
      }
      found = res[rank].mbox->arg_key[par][mi][q];
    }
    if (tid < 32) {
      for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = tp_shfl_xor_u64(found, off);
        if (o > found) found = o;
      }
      if (tid == 0) d_argmax[mi] = tp_key_id(found);
    }
    __syncthreads();
  }
  if (tid == 0) ctl->arg_seq = tag;
}

inline void launch_p2p_argmax_exchange(const NvSwitchP2pGroup& g, int rank,
                                       const float* partial_val,
                                       const int* partial_idx, int nblocks,
                                       int v0, int m, int* d_argmax,
                                       cudaStream_t st) {
  TP_CK(cudaSetDevice(g.dev_id[rank]));
  tp_argmax_exchange_kernel<<<1, 256, 0, st>>>(
      g.dres[rank], g.world, rank, partial_val, partial_idx, nblocks, v0, m,
      d_argmax);
}

// ---- co-resident grid barrier for the persistent Markov chain --------------

__device__ __forceinline__ uint64_t tp_max_u64(uint64_t a, uint64_t b) {
  return b > a ? b : a;
}

// The whole 7-step chain runs in one persistent grid. A sense-reversing
// arrival barrier joins all CTAs at each phase. The last arriver may execute
// a critical section (rank reduction / P2P exchange) and then toggles the
// sense to release the others. The launcher sizes the grid from the occupancy
// query so every CTA is resident and the spin cannot deadlock.

__device__ __forceinline__ int tp_gbar_arrive(uint32_t* cnt, uint32_t* sense,
                                             int ctas) {
  __syncthreads();
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t a = atomicAdd(cnt, 1u);
    if (a == static_cast<uint32_t>(ctas - 1)) {
      s_last = 1;
    } else {
      s_last = 0;
      const uint32_t s = tp_ld_acq_gpu_u32(sense);
      while (tp_ld_acq_gpu_u32(sense) == s) {
      }
    }
  }
  __syncthreads();
  return s_last;
}

__device__ __forceinline__ void tp_gbar_release(uint32_t* cnt,
                                               uint32_t* sense) {
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicExch(cnt, 0u);
    tp_st_rel_gpu_u32(sense, tp_ld_acq_gpu_u32(sense) ^ 1u);
  }
  __syncthreads();
}

// ---- exact gated-RNN update for one of the R=256 rows ----------------------
//
// Same 128-thread lane split, warp-shuffle order and BF16 rounding points as
// the eager markov_rnn_step_devid_kernel, so the latent vector is bit-identical.
__device__ __forceinline__ void tp_rnn_row(
    int r, const bf16* __restrict__ state_in, bf16* __restrict__ state_out,
    int prev_id, const bf16* __restrict__ markov_w1,
    const bf16* __restrict__ hstep, const bf16* __restrict__ f_rnn,
    const bf16* __restrict__ rnn_w, const bf16* __restrict__ rnn_b,
    bf16* __restrict__ latent_out, int R_, int H_) {
  const int in_dim = 2 * R_ + 2 * H_;
  const int v_r = R_ >> 3, v_h = H_ >> 3, v_in = in_dim >> 3;
  const uint4* s_v = reinterpret_cast<const uint4*>(state_in);
  const uint4* e_v =
      reinterpret_cast<const uint4*>(markov_w1 + (size_t)prev_id * R_);
  const uint4* h_v = reinterpret_cast<const uint4*>(hstep);
  const uint4* f_v = reinterpret_cast<const uint4*>(f_rnn);
  const uint4* wg =
      reinterpret_cast<const uint4*>(rnn_w + (size_t)r * in_dim);
  const uint4* wc =
      reinterpret_cast<const uint4*>(rnn_w + (size_t)(R_ + r) * in_dim);
  const uint4* wo =
      reinterpret_cast<const uint4*>(rnn_w + (size_t)(2 * R_ + r) * in_dim);
  float ag = 0.f, ac = 0.f, ao = 0.f;
  for (int i = threadIdx.x; i < v_in; i += 128) {
    uint4 vx;
    if (i < v_r) vx = s_v[i];
    else if (i < 2 * v_r) vx = e_v[i - v_r];
    else if (i < 2 * v_r + v_h) vx = h_v[i - 2 * v_r];
    else vx = f_v[i - 2 * v_r - v_h];
    const uint4 vwg = wg[i], vwc = wc[i], vwo = wo[i];
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vwg);
    const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&vwc);
    const __nv_bfloat162* bo = reinterpret_cast<const __nv_bfloat162*>(&vwo);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 fx = __bfloat1622float2(bx[q]);
      float2 fg = __bfloat1622float2(bg[q]);
      float2 fc = __bfloat1622float2(bc[q]);
      float2 fo = __bfloat1622float2(bo[q]);
      ag += fx.x * fg.x + fx.y * fg.y;
      ac += fx.x * fc.x + fx.y * fc.y;
      ao += fx.x * fo.x + fx.y * fo.y;
    }
  }
  ag = tp_warp_sum(ag);
  ac = tp_warp_sum(ac);
  ao = tp_warp_sum(ao);
  __shared__ float sg[4], sc[4], so[4];
  if ((threadIdx.x & 31) == 0) {
    sg[threadIdx.x >> 5] = ag;
    sc[threadIdx.x >> 5] = ac;
    so[threadIdx.x >> 5] = ao;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const float g_raw =
        sg[0] + sg[1] + sg[2] + sg[3] + tp_b2f(rnn_b[r]);
    const float c_raw =
        sc[0] + sc[1] + sc[2] + sc[3] + tp_b2f(rnn_b[R_ + r]);
    const float o_raw =
        so[0] + so[1] + so[2] + so[3] + tp_b2f(rnn_b[2 * R_ + r]);
    const float g = tp_b2f(tp_f2b(1.0f / (1.0f + expf(-g_raw))));
    const float kept = tp_b2f(tp_f2b(g * tp_b2f(state_in[r])));
    const float omg = tp_b2f(tp_f2b(1.0f - g));
    const float cand = tp_b2f(tp_f2b(tanhf(c_raw)));
    const float blend = tp_b2f(tp_f2b(omg * cand));
    state_out[r] = tp_f2b(kept + blend);
    latent_out[r] = tp_f2b(tanhf(o_raw));
  }
  __syncthreads();  // protect sg/sc/so reuse across rows on this CTA
}

// ---- persistent vocabulary-sharded 7-step Markov chain --------------------
//
// One co-resident grid per rank runs all seven steps. Each warp streams a
// strided slice of this rank's w_fold shard for the current latent; the shard
// is 25.6 MiB at TP=4 and stays L2-resident across the seven passes. The last
// arriver of each step reduces all warp candidates and exchanges the 64-bit
// order-preserving (score, global_id) key with every rank through P2P
// mailboxes. Arithmetic matches the TP=1 eager chain exactly.
__global__ void tp_markov_chain_kernel(
    const bf16* __restrict__ markov_w1, const bf16* __restrict__ rnn_w,
    const bf16* __restrict__ rnn_b, const bf16* __restrict__ w_fold,
    const bf16* __restrict__ b_fold, const bf16* __restrict__ z_base,
    const bf16* __restrict__ hstep, const bf16* __restrict__ f_rnn,
    int* __restrict__ d_ids, bf16* __restrict__ state,
    bf16* __restrict__ latent, const TpRankRes* __restrict__ res, int rank,
    int world, int V, int v0, int S, int R_, int H_, int steps, float cap,
    int z_stride, int z_off, int b_off) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ctas = gridDim.x;
  const int gwarp = blockIdx.x * 4 + warp;
  const int nwarp = ctas * 4;
  TpCtl* ctl = res[rank].ctl;

  __shared__ uint32_t s_seq;
  if (tid == 0) s_seq = ctl->mk_seq;
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t par = seq & 1u;

  for (int j = 0; j < steps; ++j) {
    // ---- RNN update for every state row (exact eager mapping) ----------
    const int prev_id = d_ids[j];
    const bf16* h_j = hstep + (size_t)j * H_;
    bf16* s_in = state + (size_t)(j & 1) * R_;
    bf16* s_out = state + (size_t)((j + 1) & 1) * R_;
    for (int r = blockIdx.x; r < R_; r += ctas) {
      tp_rnn_row(r, s_in, s_out, prev_id, markov_w1, h_j, f_rnn, rnn_w,
                 rnn_b, latent, R_, H_);
    }
    int last = tp_gbar_arrive(&ctl->gbar_cnt, &ctl->gbar_sense, ctas);
    if (last) tp_gbar_release(&ctl->gbar_cnt, &ctl->gbar_sense);

    // ---- phase D: shard GEMV dots -> raw accumulator ------------------
    const uint4 vx = reinterpret_cast<const uint4*>(latent)[lane];
    const __nv_bfloat162* lbx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const float2 lf0 = __bfloat1622float2(lbx[0]);
    const float2 lf1 = __bfloat1622float2(lbx[1]);
    const float2 lf2 = __bfloat1622float2(lbx[2]);
    const float2 lf3 = __bfloat1622float2(lbx[3]);
    float* raw = res[rank].raw;
    for (int vl = gwarp; vl < S; vl += nwarp) {
      const uint4 vw =
          reinterpret_cast<const uint4*>(w_fold + (size_t)vl * R_)[lane];
      const __nv_bfloat162* bw =
          reinterpret_cast<const __nv_bfloat162*>(&vw);
      const float2 fw0 = __bfloat1622float2(bw[0]);
      const float2 fw1 = __bfloat1622float2(bw[1]);
      const float2 fw2 = __bfloat1622float2(bw[2]);
      const float2 fw3 = __bfloat1622float2(bw[3]);
      float acc = lf0.x * fw0.x + lf0.y * fw0.y + lf1.x * fw1.x +
                  lf1.y * fw1.y + lf2.x * fw2.x + lf2.y * fw2.y +
                  lf3.x * fw3.x + lf3.y * fw3.y;
      acc = tp_warp_sum(acc);
      if (lane == 0) raw[vl] = acc;
    }
    last = tp_gbar_arrive(&ctl->gbar_cnt, &ctl->gbar_sense, ctas);
    if (last) tp_gbar_release(&ctl->gbar_cnt, &ctl->gbar_sense);

    // ---- phase S: one thread per row, coalesced scalar softcap + key --
    uint64_t mykey = 0;
    const int gid = blockIdx.x * 128 + tid;
    const int nt = ctas * 128;
    const bf16* zj = z_base + (size_t)j * z_stride + z_off;
    const bf16* bf_base = b_fold + b_off;
    for (int vl = gid; vl < S; vl += nt) {
      const int vg = v0 + vl;
      const float bias_raw = tp_b2f(tp_f2b(raw[vl]));
      const float bias =
          tp_b2f(tp_f2b(tp_b2f(bf_base[vl]) + bias_raw));
      const float sum_bf =
          tp_b2f(tp_f2b(tp_b2f(zj[vl]) + bias));
      const float score =
          tp_b2f(tp_f2b(cap * tanhf(sum_bf / cap)));
      mykey = tp_max_u64(mykey, tp_candidate_key(score, vg));
    }
    __shared__ uint64_t sk[128];
    sk[tid] = mykey;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
      if (tid < s && sk[tid + s] > sk[tid]) sk[tid] = sk[tid + s];
      __syncthreads();
    }
    if (tid == 0) res[rank].pk[blockIdx.x] = sk[0];

    // ---- grid join; last CTA reduces CTA keys + P2P exchange ----------
    last = tp_gbar_arrive(&ctl->gbar_cnt, &ctl->gbar_sense, ctas);
    if (last) {
      uint64_t rk = 0;
      for (int c = tid; c < ctas; c += 128)
        rk = tp_max_u64(rk, res[rank].pk[c]);
      sk[tid] = rk;
      __syncthreads();
      for (int s = 64; s > 0; s >>= 1) {
        if (tid < s && sk[tid + s] > sk[tid]) sk[tid] = sk[tid + s];
        __syncthreads();
      }
      const uint32_t tag = seq * 8u + static_cast<uint32_t>(j) + 1u;
      if (tid < 32) {
        uint64_t found = 0;
        if (tid < world) {
          const int q = tid;
          TpMailbox* mb = res[q].mbox;
          mb->key[par][j][rank] = sk[0];
          tp_st_rel_sys_u32(&mb->tag[par][j][rank], tag);
          const uint32_t* tt = &res[rank].mbox->tag[par][j][q];
          while (tp_ld_acq_sys_u32(tt) != tag) {
          }
          found = res[rank].mbox->key[par][j][q];
        }
        for (int off = 16; off > 0; off >>= 1)
          found = tp_max_u64(found, tp_shfl_xor_u64(found, off));
        if (tid == 0) d_ids[j + 1] = tp_key_id(found);
      }
      tp_gbar_release(&ctl->gbar_cnt, &ctl->gbar_sense);
    }
  }
  if (tid == 0 && blockIdx.x == 0) ctl->mk_seq = seq + 1u;
}

// Tuned co-resident grid: 8 CTAs/SM (see launcher). The test caches this so
// the per-chain launcher stays a pure enqueue (no device queries).
inline int tp_markov_grid(int num_sms) { return num_sms * 8; }

inline void launch_sharded_markov_7step_tp(
    const NvSwitchP2pGroup& g, int rank,
    const bf16* markov_w1, const bf16* rnn_w, const bf16* rnn_b,
    const bf16* w_fold_shard, const bf16* b_fold, const bf16* z_base,
    const bf16* hstep, const bf16* f_rnn, int* d_ids, bf16* state,
    bf16* latent, int V, int v0,
    int S, int R, int H, int steps, float cap, int ctas,
    cudaStream_t st, bool local_sharded = false) {
  TP_CK(cudaSetDevice(g.dev_id[rank]));
  TP_CK(cudaMemsetAsync(state, 0, 2 * R * sizeof(bf16), st));
  int grid = ctas;
  if (grid <= 0) {
    int dev = 0;
    TP_CK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    TP_CK(cudaGetDeviceProperties(&prop, dev));
    int max_blocks = 1;
    TP_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, tp_markov_chain_kernel, 128, 0));
    grid = prop.multiProcessorCount * max_blocks;
    const int cap_grid = prop.multiProcessorCount * 8;
    if (grid > cap_grid) grid = cap_grid;
  }
  const int z_stride = local_sharded ? S : V;
  const int z_off = local_sharded ? 0 : v0;
  const int b_off = local_sharded ? 0 : v0;
  tp_markov_chain_kernel<<<grid, 128, 0, st>>>(
      markov_w1, rnn_w, rnn_b, w_fold_shard, b_fold, z_base, hstep, f_rnn,
      d_ids, state, latent, g.dres[rank], rank, g.world,
      V, v0, S, R, H, steps, cap, z_stride, z_off, b_off);
}

}  // namespace umminfer::tp
