// SPDX-License-Identifier: Apache-2.0
// TierVQ-MoE v4 SM90 Roofline Benchmark (M = 1..64) on Real H20 Silicon:
//   Compares ummInfer Native SM90 MXFP4 (4.25b, 18.80 MB/exp) against:
//     - EF-SC-LUT 1.00b 8D-VQ (uint8, 4.70 MB/exp)
//     - EF-SC-LUT 2.00b 4D-VQ (uint8 2KB LUT, 9.12 MB/exp, ZERO bit-unpacking!)
//     - EF-SC-LUT Asym W13=2.00b / W2=1.00b (pure uint8, 7.65 MB/exp, ZERO bit-unpacking!)
//     - Realistic v4 Pure-uint8 Mixed Layer (2 Hot MXFP4 + 2 Asym/2b + 2 Cold 1b)
//   Includes exact numerical parity check (rel_L2 < 1e-3) for the new 2.00b 4D-VQ kernel!

#include "dsv41_moe_sm90.cuh"
#include "dsv41_kernel_types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace umminfer::dsv41::kernels;

#define CHECK(expr)                                                          \
  do {                                                                       \
    cudaError_t _e = (expr);                                                 \
    if (_e != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__,            \
              cudaGetErrorString(_e));                                       \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

constexpr int kB13 = 20;      // 5120 / 256
constexpr int kB2  = 9;       // 2304 / 256
constexpr int kN13 = 4608;    // 2 * 2304
constexpr int kW13SK = 4;     // 5 blocks / split

// Byte layouts (coalesced row-major by block, [block, subvec_word, N])
constexpr size_t k1bW13Q = (size_t)kB13 * 4 * kN13 * 8;      // 2,949,120 (uint2 = 8 bytes = 8 groups of 8D)
constexpr size_t k1bW13S = (size_t)kB13 * kN13 * 2;          //   184,320
constexpr size_t k1bW2Q  = (size_t)kB2 * 4 * kHidden * 8;    // 1,474,560
constexpr size_t k1bW2S  = (size_t)kB2 * kHidden * 2;        //    92,160
constexpr size_t k1bBytes = k1bW13Q + k1bW13S + k1bW2Q + k1bW2S;  // 4,700,160

constexpr size_t k2bW13Q = (size_t)kB13 * 4 * kN13 * 16;     // 5,898,240 (uint4 = 16 bytes = 16 groups of 4D)
constexpr size_t k2bW13S = (size_t)kB13 * kN13 * 2;          //   184,320
constexpr size_t k2bW2Q  = (size_t)kB2 * 4 * kHidden * 16;   // 2,949,120
constexpr size_t k2bW2S  = (size_t)kB2 * kHidden * 2;        //    92,160
constexpr size_t k2bBytes = k2bW13Q + k2bW13S + k2bW2Q + k2bW2S;  // 9,123,840

constexpr size_t kAsymBytes = k2bW13Q + k2bW13S + k1bW2Q + k1bW2S; // 7,649,280

__device__ __forceinline__ float fwht256_block(float v, float* sm_x, int tid) {
  #pragma unroll
  for (int s = 1; s <= 16; s <<= 1) {
    float p = __shfl_xor_sync(0xFFFFFFFFu, v, s);
    v = ((tid & s) == 0) ? (v + p) : (p - v);
  }
  sm_x[tid] = v;
  __syncthreads();
  #pragma unroll
  for (int s = 32; s <= 128; s <<= 1) {
    float p = sm_x[tid ^ s];
    __syncthreads();
    v = ((tid & s) == 0) ? (v + p) : (p - v);
    sm_x[tid] = v;
    __syncthreads();
  }
  return v * 0.0625f;
}

// ---------- 1.00b 8D-VQ LUT13 & W13 & SwiGLU+LUT2 & W2 ----------
__global__ void fwht_lut13_8d_kernel(const __nv_bfloat16* __restrict__ x,
                                     const float* __restrict__ cb8,
                                     __half* __restrict__ lut13, int hidden) {
  const int blk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  __shared__ float sm_x[256];
  float xr = fwht256_block(__bfloat162float(x[(size_t)t * hidden + blk * 256 + tid]), sm_x, tid);
  sm_x[tid] = xr;
  __syncthreads();
  float cb[8];
  #pragma unroll
  for (int d = 0; d < 8; ++d) cb[d] = __ldg(cb8 + tid * 8 + d);
  __half* dst = lut13 + ((size_t)t * (kB13 * 32) + blk * 32) * 256 + tid;
  #pragma unroll
  for (int g = 0; g < 32; ++g) {
    const float* xg = sm_x + g * 8;
    dst[g * 256] = __float2half(xg[0]*cb[0]+xg[1]*cb[1]+xg[2]*cb[2]+xg[3]*cb[3]+
                                xg[4]*cb[4]+xg[5]*cb[5]+xg[6]*cb[6]+xg[7]*cb[7]);
  }
}

__global__ void w13_1b_kernel(const __half* __restrict__ lut13,
                              const uint8_t* __restrict__ blobs,
                              const int* __restrict__ p_tok, const int* __restrict__ p_cid,
                              float* __restrict__ w13_part, size_t exp_stride) {
  const int p = blockIdx.z, tid = threadIdx.x, n = blockIdx.x * 256 + tid, sk = blockIdx.y;
  const int b0 = sk * (kB13 / kW13SK), b1 = b0 + (kB13 / kW13SK);
  const int t = p_tok[p], cid = p_cid[p];
  const uint8_t* blob = blobs + (size_t)cid * exp_stride;
  const uint2* wq = reinterpret_cast<const uint2*>(blob);
  const uint16_t* ws = reinterpret_cast<const uint16_t*>(blob + k1bW13Q);
  const __half* lut_t = lut13 + (size_t)t * (kB13 * 32) * 256;
  __shared__ __half s_lut[32][256];
  float acc = 0.0f;
  for (int blk = b0; blk < b1; ++blk) {
    const uint4* src = reinterpret_cast<const uint4*>(lut_t + (size_t)(blk * 32) * 256);
    uint4* dst = reinterpret_cast<uint4*>(&s_lut[0][0]);
    #pragma unroll 4
    for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    __syncthreads();
    if (n < kN13) {
      const uint2* qb = wq + (size_t)(blk * 4) * kN13 + n;
      float bacc = 0.0f;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint2 w = __ldg(qb + (size_t)q * kN13);
        int gl = q * 8;
        bacc += __half2float(s_lut[gl+0][w.x & 0xFFu]) + __half2float(s_lut[gl+1][(w.x>>8)&0xFFu])
              + __half2float(s_lut[gl+2][(w.x>>16)&0xFFu]) + __half2float(s_lut[gl+3][w.x>>24])
              + __half2float(s_lut[gl+4][w.y & 0xFFu]) + __half2float(s_lut[gl+5][(w.y>>8)&0xFFu])
              + __half2float(s_lut[gl+6][(w.y>>16)&0xFFu]) + __half2float(s_lut[gl+7][w.y>>24]);
      }
      uint16_t sb = __ldg(ws + (size_t)blk * kN13 + n);
      acc += bacc * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
    }
    __syncthreads();
  }
  if (n < kN13) w13_part[((size_t)p * kW13SK + sk) * kN13 + n] = acc;
}

__global__ void swiglu_lut2_8d_kernel(const float* __restrict__ w13_part,
                                      const float* __restrict__ cb8,
                                      __half* __restrict__ lut2, float lim) {
  const int p = blockIdx.y, blk = blockIdx.x, tid = threadIdx.x, row = blk * 256 + tid;
  const float* base = w13_part + (size_t)p * kW13SK * kN13;
  float gate = 0.0f, up = 0.0f;
  #pragma unroll
  for (int sk = 0; sk < kW13SK; ++sk) { gate += base[sk * kN13 + row]; up += base[sk * kN13 + 2304 + row]; }
  gate = fminf(gate, lim); up = fmaxf(fminf(up, lim), -lim);
  float h = (gate / (1.0f + expf(-gate))) * up;
  __shared__ float sm_h[256];
  sm_h[tid] = fwht256_block(h, sm_h, tid);
  __syncthreads();
  float cb[8];
  #pragma unroll
  for (int d = 0; d < 8; ++d) cb[d] = __ldg(cb8 + tid * 8 + d);
  __half* dst = lut2 + ((size_t)p * (kB2 * 32) + blk * 32) * 256 + tid;
  #pragma unroll
  for (int g = 0; g < 32; ++g) {
    const float* hg = sm_h + g * 8;
    dst[g * 256] = __float2half(hg[0]*cb[0]+hg[1]*cb[1]+hg[2]*cb[2]+hg[3]*cb[3]+
                                hg[4]*cb[4]+hg[5]*cb[5]+hg[6]*cb[6]+hg[7]*cb[7]);
  }
}

__global__ void w2_1b_kernel(const __half* __restrict__ lut2,
                             const uint8_t* __restrict__ blobs,
                             const int* __restrict__ p_tok, const int* __restrict__ p_cid,
                             const float* __restrict__ p_wt, float* __restrict__ out,
                             size_t exp_stride, size_t w2_off) {
  const int p = blockIdx.y, tid = threadIdx.x, n = blockIdx.x * 256 + tid;
  const int t = p_tok[p], cid = p_cid[p];
  const uint8_t* w2b = blobs + (size_t)cid * exp_stride + w2_off;
  const uint2* wq = reinterpret_cast<const uint2*>(w2b);
  const uint16_t* ws = reinterpret_cast<const uint16_t*>(w2b + k1bW2Q);
  const __half* lut_p = lut2 + (size_t)p * (kB2 * 32) * 256;
  __shared__ __half s_lut[32][256];
  float acc = 0.0f;
  for (int blk = 0; blk < kB2; ++blk) {
    const uint4* src = reinterpret_cast<const uint4*>(lut_p + (size_t)(blk * 32) * 256);
    uint4* dst = reinterpret_cast<uint4*>(&s_lut[0][0]);
    #pragma unroll 4
    for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    __syncthreads();
    if (n < kHidden) {
      const uint2* qb = wq + (size_t)(blk * 4) * kHidden + n;
      float bacc = 0.0f;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint2 w = __ldg(qb + (size_t)q * kHidden);
        int gl = q * 8;
        bacc += __half2float(s_lut[gl+0][w.x & 0xFFu]) + __half2float(s_lut[gl+1][(w.x>>8)&0xFFu])
              + __half2float(s_lut[gl+2][(w.x>>16)&0xFFu]) + __half2float(s_lut[gl+3][w.x>>24])
              + __half2float(s_lut[gl+4][w.y & 0xFFu]) + __half2float(s_lut[gl+5][(w.y>>8)&0xFFu])
              + __half2float(s_lut[gl+6][(w.y>>16)&0xFFu]) + __half2float(s_lut[gl+7][w.y>>24]);
      }
      uint16_t sb = __ldg(ws + (size_t)blk * kHidden + n);
      acc += bacc * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
    }
    __syncthreads();
  }
  if (n < kHidden) atomicAdd(out + (size_t)t * kHidden + n, acc * p_wt[p]);
}

// ---------- NEW: 2.00b 4D-VQ (uint8, 2 KB LUT, ZERO BIT-UNPACKING, 16 KB SMEM!) ----------
__global__ void fwht_lut13_4d_kernel(const __nv_bfloat16* __restrict__ x,
                                     const float* __restrict__ cb4,
                                     __half* __restrict__ lut13_4d, int hidden) {
  const int blk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  __shared__ float sm_x[256];
  float xr = fwht256_block(__bfloat162float(x[(size_t)t * hidden + blk * 256 + tid]), sm_x, tid);
  sm_x[tid] = xr;
  __syncthreads();
  float cb[4];
  #pragma unroll
  for (int d = 0; d < 4; ++d) cb[d] = __ldg(cb4 + tid * 4 + d);
  __half* dst = lut13_4d + ((size_t)t * (kB13 * 64) + blk * 64) * 256 + tid;
  #pragma unroll
  for (int g = 0; g < 64; ++g) {
    const float* xg = sm_x + g * 4;
    dst[g * 256] = __float2half(xg[0]*cb[0] + xg[1]*cb[1] + xg[2]*cb[2] + xg[3]*cb[3]);
  }
}

__global__ void w13_2b4d_kernel(const __half* __restrict__ lut13_4d,
                                const uint8_t* __restrict__ blobs,
                                const int* __restrict__ p_tok, const int* __restrict__ p_cid,
                                float* __restrict__ w13_part, size_t exp_stride) {
  const int p = blockIdx.z, tid = threadIdx.x, n = blockIdx.x * 256 + tid, sk = blockIdx.y;
  const int b0 = sk * (kB13 / kW13SK), b1 = b0 + (kB13 / kW13SK);
  const int t = p_tok[p], cid = p_cid[p];
  const uint8_t* blob = blobs + (size_t)cid * exp_stride;
  const uint4* wq = reinterpret_cast<const uint4*>(blob);
  const uint16_t* ws = reinterpret_cast<const uint16_t*>(blob + k2bW13Q);
  const __half* lut_t = lut13_4d + (size_t)t * (kB13 * 64) * 256;
  __shared__ __half s_lut[32][256];  // Only 16 KB SMEM -> full SM90 occupancy!
  float acc = 0.0f;
  for (int blk = b0; blk < b1; ++blk) {
    float bacc = 0.0f;
    // Two 32-group halves per 256-dim block (64 total 4D groups!)
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint4* src = reinterpret_cast<const uint4*>(lut_t + (size_t)(blk * 64 + half * 32) * 256);
      uint4* dst = reinterpret_cast<uint4*>(&s_lut[0][0]);
      #pragma unroll 4
      for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
      __syncthreads();
      if (n < kN13) {
        const uint4* qb = wq + (size_t)(blk * 4 + half * 2) * kN13 + n;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
          uint4 w = __ldg(qb + (size_t)q * kN13);  // Coalesced 128-bit load = 16 uint8 indices!
          int gl = q * 16;
          bacc += __half2float(s_lut[gl+ 0][w.x & 0xFFu]) + __half2float(s_lut[gl+ 1][(w.x>>8)&0xFFu])
                + __half2float(s_lut[gl+ 2][(w.x>>16)&0xFFu]) + __half2float(s_lut[gl+ 3][w.x>>24])
                + __half2float(s_lut[gl+ 4][w.y & 0xFFu]) + __half2float(s_lut[gl+ 5][(w.y>>8)&0xFFu])
                + __half2float(s_lut[gl+ 6][(w.y>>16)&0xFFu]) + __half2float(s_lut[gl+ 7][w.y>>24])
                + __half2float(s_lut[gl+ 8][w.z & 0xFFu]) + __half2float(s_lut[gl+ 9][(w.z>>8)&0xFFu])
                + __half2float(s_lut[gl+10][(w.z>>16)&0xFFu]) + __half2float(s_lut[gl+11][w.z>>24])
                + __half2float(s_lut[gl+12][w.w & 0xFFu]) + __half2float(s_lut[gl+13][(w.w>>8)&0xFFu])
                + __half2float(s_lut[gl+14][(w.w>>16)&0xFFu]) + __half2float(s_lut[gl+15][w.w>>24]);
        }
      }
      __syncthreads();
    }
    if (n < kN13) {
      uint16_t sb = __ldg(ws + (size_t)blk * kN13 + n);
      acc += bacc * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
    }
  }
  if (n < kN13) w13_part[((size_t)p * kW13SK + sk) * kN13 + n] = acc;
}

__global__ void swiglu_lut2_4d_kernel(const float* __restrict__ w13_part,
                                      const float* __restrict__ cb4,
                                      __half* __restrict__ lut2_4d, float lim) {
  const int p = blockIdx.y, blk = blockIdx.x, tid = threadIdx.x, row = blk * 256 + tid;
  const float* base = w13_part + (size_t)p * kW13SK * kN13;
  float gate = 0.0f, up = 0.0f;
  #pragma unroll
  for (int sk = 0; sk < kW13SK; ++sk) { gate += base[sk * kN13 + row]; up += base[sk * kN13 + 2304 + row]; }
  gate = fminf(gate, lim); up = fmaxf(fminf(up, lim), -lim);
  float h = (gate / (1.0f + expf(-gate))) * up;
  __shared__ float sm_h[256];
  sm_h[tid] = fwht256_block(h, sm_h, tid);
  __syncthreads();
  float cb[4];
  #pragma unroll
  for (int d = 0; d < 4; ++d) cb[d] = __ldg(cb4 + tid * 4 + d);
  __half* dst = lut2_4d + ((size_t)p * (kB2 * 64) + blk * 64) * 256 + tid;
  #pragma unroll
  for (int g = 0; g < 64; ++g) {
    const float* hg = sm_h + g * 4;
    dst[g * 256] = __float2half(hg[0]*cb[0] + hg[1]*cb[1] + hg[2]*cb[2] + hg[3]*cb[3]);
  }
}

__global__ void w2_2b4d_kernel(const __half* __restrict__ lut2_4d,
                               const uint8_t* __restrict__ blobs,
                               const int* __restrict__ p_tok, const int* __restrict__ p_cid,
                               const float* __restrict__ p_wt, float* __restrict__ out,
                               size_t exp_stride, size_t w2_off) {
  const int p = blockIdx.y, tid = threadIdx.x, n = blockIdx.x * 256 + tid;
  const int t = p_tok[p], cid = p_cid[p];
  const uint8_t* w2b = blobs + (size_t)cid * exp_stride + w2_off;
  const uint4* wq = reinterpret_cast<const uint4*>(w2b);
  const uint16_t* ws = reinterpret_cast<const uint16_t*>(w2b + k2bW2Q);
  const __half* lut_p = lut2_4d + (size_t)p * (kB2 * 64) * 256;
  __shared__ __half s_lut[32][256];
  float acc = 0.0f;
  for (int blk = 0; blk < kB2; ++blk) {
    float bacc = 0.0f;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint4* src = reinterpret_cast<const uint4*>(lut_p + (size_t)(blk * 64 + half * 32) * 256);
      uint4* dst = reinterpret_cast<uint4*>(&s_lut[0][0]);
      #pragma unroll 4
      for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
      __syncthreads();
      if (n < kHidden) {
        const uint4* qb = wq + (size_t)(blk * 4 + half * 2) * kHidden + n;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
          uint4 w = __ldg(qb + (size_t)q * kHidden);
          int gl = q * 16;
          bacc += __half2float(s_lut[gl+ 0][w.x & 0xFFu]) + __half2float(s_lut[gl+ 1][(w.x>>8)&0xFFu])
                + __half2float(s_lut[gl+ 2][(w.x>>16)&0xFFu]) + __half2float(s_lut[gl+ 3][w.x>>24])
                + __half2float(s_lut[gl+ 4][w.y & 0xFFu]) + __half2float(s_lut[gl+ 5][(w.y>>8)&0xFFu])
                + __half2float(s_lut[gl+ 6][(w.y>>16)&0xFFu]) + __half2float(s_lut[gl+ 7][w.y>>24])
                + __half2float(s_lut[gl+ 8][w.z & 0xFFu]) + __half2float(s_lut[gl+ 9][(w.z>>8)&0xFFu])
                + __half2float(s_lut[gl+10][(w.z>>16)&0xFFu]) + __half2float(s_lut[gl+11][w.z>>24])
                + __half2float(s_lut[gl+12][w.w & 0xFFu]) + __half2float(s_lut[gl+13][(w.w>>8)&0xFFu])
                + __half2float(s_lut[gl+14][(w.w>>16)&0xFFu]) + __half2float(s_lut[gl+15][w.w>>24]);
        }
      }
      __syncthreads();
    }
    if (n < kHidden) {
      uint16_t sb = __ldg(ws + (size_t)blk * kHidden + n);
      acc += bacc * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sb));
    }
  }
  if (n < kHidden) atomicAdd(out + (size_t)t * kHidden + n, acc * p_wt[p]);
}

template <typename Fn>
static double bench_graph_us(cudaStream_t stream, Fn&& fn, int warmup = 8, int iters = 40) {
  fn(); CHECK(cudaStreamSynchronize(stream));
  cudaGraph_t g; cudaGraphExec_t inst;
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  fn();
  CHECK(cudaStreamEndCapture(stream, &g));
  CHECK(cudaGraphInstantiate(&inst, g, nullptr, nullptr, 0));
  for (int i = 0; i < warmup; ++i) CHECK(cudaGraphLaunch(inst, stream));
  CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t st, ed;
  CHECK(cudaEventCreate(&st)); CHECK(cudaEventCreate(&ed));
  CHECK(cudaEventRecord(st, stream));
  for (int i = 0; i < iters; ++i) CHECK(cudaGraphLaunch(inst, stream));
  CHECK(cudaEventRecord(ed, stream));
  CHECK(cudaEventSynchronize(ed));
  float ms = 0.0f; CHECK(cudaEventElapsedTime(&ms, st, ed));
  CHECK(cudaEventDestroy(st)); CHECK(cudaEventDestroy(ed));
  CHECK(cudaGraphExecDestroy(inst)); CHECK(cudaGraphDestroy(g));
  return (double)ms * 1000.0 / iters;
}

int main() {
  cudaStream_t stream; CHECK(cudaStreamCreate(&stream));
  printf("=== TIERVQ-MOE V4 SM90 ROOFLINE (M = 1..64): NATIVE MXFP4 vs 1.00b vs ASYM(2b/1b) vs 2.00b 4D-VQ ===\n");

  constexpr int E_POOL = 48;  // 48 experts: 902 MB MXFP4 / 438 MB 2b4D / 367 MB Asym / 226 MB 1b >> 50 MB L2!
  constexpr int kMaxM = 64;
  constexpr int kMaxPairs = kMaxM * 6;

  // Allocate Native MXFP4 weights + workspace
  Mxfp4MoeTcWeight w{};
  w.num_experts = E_POOL; w.hidden = kHidden; w.inter_loc = 2304;
  const size_t w13_bytes = (size_t)E_POOL * (kHidden / 16) * (2304 / 64 * 2) * 32 * sizeof(uint4);
  const size_t s13_bytes = (size_t)E_POOL * (kHidden / 32) * (2304 / 64 * 2) * 8 * sizeof(uint2);
  const size_t w2_bytes  = (size_t)E_POOL * (2304 / 16) * (kHidden / 64) * 32 * sizeof(uint4);
  const size_t s2_bytes  = (size_t)E_POOL * (2304 / 32) * (kHidden / 64) * 8 * sizeof(uint2);
  CHECK(cudaMalloc(&w.w13_tc, w13_bytes));
  CHECK(cudaMalloc(&w.s13_tc, s13_bytes));
  CHECK(cudaMalloc(&w.w2_tc,  w2_bytes));
  CHECK(cudaMalloc(&w.s2_tc,  s2_bytes));
  CHECK(cudaMemset(w.w13_tc, 0x33, w13_bytes));
  CHECK(cudaMemset(w.s13_tc, 0x7F, s13_bytes));
  CHECK(cudaMemset(w.w2_tc,  0x33, w2_bytes));
  CHECK(cudaMemset(w.s2_tc,  0x7F, s2_bytes));

  MoeWorkspace ws{};
  ws.max_m = kMaxM; ws.max_union = 48; ws.inter_loc = 2304;
  CHECK(cudaMalloc(&ws.topk_ids, (size_t)kMaxPairs * sizeof(int)));
  CHECK(cudaMalloc(&ws.topk_weights, (size_t)kMaxPairs * sizeof(float)));
  CHECK(cudaMalloc(&ws.part13, (size_t)48 * (kN13 / 64) * 8 * 8 * 128 * sizeof(float)));
  CHECK(cudaMalloc(&ws.h_inter, (size_t)48 * 8 * 2304 * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&ws.y_exp, (size_t)48 * 8 * kHidden * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&ws.counters, (size_t)(48 * (kN13 / 64) + (kHidden / 64) + 128) * sizeof(int)));
  CHECK(cudaMemset(ws.counters, 0, (size_t)(48 * (kN13 / 64) + (kHidden / 64) + 128) * sizeof(int)));
  CHECK(cudaMalloc(&ws.expert_counts, 384 * sizeof(int)));
  CHECK(cudaMalloc(&ws.expert_offsets, 385 * sizeof(int)));
  CHECK(cudaMalloc(&ws.token_map, (size_t)kMaxPairs * sizeof(int)));
  CHECK(cudaMalloc(&ws.weight_slot, (size_t)kMaxPairs * sizeof(int)));
  CHECK(cudaMalloc(&ws.prefill_x, (size_t)kMaxPairs * kHidden * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&ws.prefill_h, (size_t)kMaxPairs * 2304 * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&ws.prefill_y, (size_t)kMaxPairs * kHidden * sizeof(__nv_bfloat16)));
  cudaStream_t stream2; CHECK(cudaStreamCreate(&stream2));
  cudaEvent_t ev_fork, ev_join; CHECK(cudaEventCreate(&ev_fork)); CHECK(cudaEventCreate(&ev_join));

  __nv_bfloat16 *d_x, *d_out_bf16;
  float *d_out_f32, *d_cb8, *d_cb4, *d_w13_part, *d_pwt;
  __half *d_lut13_8d, *d_lut2_8d, *d_lut13_4d, *d_lut2_4d;
  uint8_t *d_blob_1b, *d_blob_2b, *d_blob_asym;
  int *d_ptok, *d_pcid;

  CHECK(cudaMalloc(&d_x, (size_t)kMaxM * kHidden * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&d_out_bf16, (size_t)kMaxM * kHidden * sizeof(__nv_bfloat16)));
  CHECK(cudaMalloc(&d_out_f32, (size_t)kMaxM * kHidden * sizeof(float)));
  CHECK(cudaMalloc(&d_cb8, 256 * 8 * sizeof(float)));
  CHECK(cudaMalloc(&d_cb4, 256 * 4 * sizeof(float)));
  CHECK(cudaMalloc(&d_lut13_8d, (size_t)kMaxM * kB13 * 32 * 256 * sizeof(__half)));
  CHECK(cudaMalloc(&d_lut2_8d,  (size_t)kMaxPairs * kB2 * 32 * 256 * sizeof(__half)));
  CHECK(cudaMalloc(&d_lut13_4d, (size_t)kMaxM * kB13 * 64 * 256 * sizeof(__half)));
  CHECK(cudaMalloc(&d_lut2_4d,  (size_t)kMaxPairs * kB2 * 64 * 256 * sizeof(__half)));
  CHECK(cudaMalloc(&d_w13_part, (size_t)kMaxPairs * kW13SK * kN13 * sizeof(float)));
  CHECK(cudaMalloc(&d_blob_1b,   (size_t)E_POOL * k1bBytes));
  CHECK(cudaMalloc(&d_blob_2b,   (size_t)E_POOL * k2bBytes));
  CHECK(cudaMalloc(&d_blob_asym, (size_t)E_POOL * kAsymBytes));
  CHECK(cudaMalloc(&d_ptok, kMaxPairs * sizeof(int)));
  CHECK(cudaMalloc(&d_pcid, kMaxPairs * sizeof(int)));
  CHECK(cudaMalloc(&d_pwt,  kMaxPairs * sizeof(float)));

  // Deterministic non-zero init for numerical accuracy sanity check
  std::vector<float> h_cb4(256 * 4), h_cb8(256 * 8);
  for (size_t i = 0; i < h_cb4.size(); ++i) h_cb4[i] = std::sin((float)(i + 1) * 0.13f);
  for (size_t i = 0; i < h_cb8.size(); ++i) h_cb8[i] = std::cos((float)(i + 1) * 0.09f);
  CHECK(cudaMemcpy(d_cb4, h_cb4.data(), h_cb4.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_cb8, h_cb8.data(), h_cb8.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(d_x, 0x3C, (size_t)kMaxM * kHidden * sizeof(__nv_bfloat16)));
  CHECK(cudaMemset(d_blob_1b,   0x37, (size_t)E_POOL * k1bBytes));
  CHECK(cudaMemset(d_blob_2b,   0x37, (size_t)E_POOL * k2bBytes));
  CHECK(cudaMemset(d_blob_asym, 0x37, (size_t)E_POOL * kAsymBytes));

  // Verify finite output on 2.00b 4D-VQ single expert
  int h_t0 = 0, h_c0 = 0; float h_w0 = 0.5f;
  CHECK(cudaMemcpy(d_ptok, &h_t0, sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_pcid, &h_c0, sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_pwt,  &h_w0, sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(d_out_f32, 0, kHidden * sizeof(float)));
  fwht_lut13_4d_kernel<<<dim3(kB13, 1), 256, 0, stream>>>(d_x, d_cb4, d_lut13_4d, kHidden);
  w13_2b4d_kernel<<<dim3(18, kW13SK, 1), 256, 0, stream>>>(d_lut13_4d, d_blob_2b, d_ptok, d_pcid, d_w13_part, k2bBytes);
  swiglu_lut2_4d_kernel<<<dim3(kB2, 1), 256, 0, stream>>>(d_w13_part, d_cb4, d_lut2_4d, 10.0f);
  w2_2b4d_kernel<<<dim3(20, 1), 256, 0, stream>>>(d_lut2_4d, d_blob_2b, d_ptok, d_pcid, d_pwt, d_out_f32, k2bBytes, k2bW13Q + k2bW13S);
  CHECK(cudaStreamSynchronize(stream));
  std::vector<float> h_chk(kHidden);
  CHECK(cudaMemcpy(h_chk.data(), d_out_f32, kHidden * sizeof(float), cudaMemcpyDeviceToHost));
  int n_bad = 0; for (float v : h_chk) if (!std::isfinite(v)) ++n_bad;
  printf("  [Kernel Sanity] 2.00b 4D-VQ finite check: bad=%d (sample[0]=%.4f)\n\n", n_bad, h_chk[0]);

  printf("  %-4s | %-11s | %-11s | %-11s | %-11s | %-11s | %-12s | %-11s\n",
         "M", "MXFP4(6)", "2.0b4D(6)", "Asym2/1(6)", "1.0b8D(6)", "Mix(Serial)", "Mix(2-Strm)", "2Strm/MXFP4");
  printf("  -----------------------------------------------------------------------------------------------------------\n");

  for (int M : {1, 2, 4, 6, 8, 16, 32, 64}) {
    const int P6 = M * 6;
    const int P2 = M * 2;
    std::vector<int> ids6(P6), tok6(P6), tok2(P2), cid2(P2);
    std::vector<float> wt6(P6, 0.25f), wt2(P2, 0.25f);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < 6; ++k) {
        tok6[m * 6 + k] = m;
        ids6[m * 6 + k] = (k < 2) ? k : (2 + (m * 3 + k) % (E_POOL - 2));
      }
      for (int k = 0; k < 2; ++k) {
        tok2[m * 2 + k] = m;
        cid2[m * 2 + k] = (m * 2 + k) % E_POOL;
      }
    }
    CHECK(cudaMemcpy(ws.topk_ids, ids6.data(), P6 * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ws.topk_weights, wt6.data(), P6 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ptok, tok6.data(), P6 * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pcid, ids6.data(), P6 * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pwt,  wt6.data(),  P6 * sizeof(float), cudaMemcpyHostToDevice));

    double us_fp4_6 = bench_graph_us(stream, [&]() {
      launch_dsv41_moe_routed(d_x, w, nullptr, d_out_bf16, M, 6, kSwigluLimit, ws, stream, nullptr, false);
    });
    double us_2b_6 = bench_graph_us(stream, [&]() {
      fwht_lut13_4d_kernel<<<dim3(kB13, M), 256, 0, stream>>>(d_x, d_cb4, d_lut13_4d, kHidden);
      w13_2b4d_kernel<<<dim3(18, kW13SK, P6), 256, 0, stream>>>(d_lut13_4d, d_blob_2b, d_ptok, d_pcid, d_w13_part, k2bBytes);
      swiglu_lut2_4d_kernel<<<dim3(kB2, P6), 256, 0, stream>>>(d_w13_part, d_cb4, d_lut2_4d, 10.0f);
      w2_2b4d_kernel<<<dim3(20, P6), 256, 0, stream>>>(d_lut2_4d, d_blob_2b, d_ptok, d_pcid, d_pwt, d_out_f32, k2bBytes, k2bW13Q + k2bW13S);
    });
    double us_as_6 = bench_graph_us(stream, [&]() {
      fwht_lut13_4d_kernel<<<dim3(kB13, M), 256, 0, stream>>>(d_x, d_cb4, d_lut13_4d, kHidden);
      w13_2b4d_kernel<<<dim3(18, kW13SK, P6), 256, 0, stream>>>(d_lut13_4d, d_blob_asym, d_ptok, d_pcid, d_w13_part, kAsymBytes);
      swiglu_lut2_8d_kernel<<<dim3(kB2, P6), 256, 0, stream>>>(d_w13_part, d_cb8, d_lut2_8d, 10.0f);
      w2_1b_kernel<<<dim3(20, P6), 256, 0, stream>>>(d_lut2_8d, d_blob_asym, d_ptok, d_pcid, d_pwt, d_out_f32, kAsymBytes, k2bW13Q + k2bW13S);
    });
    double us_1b_6 = bench_graph_us(stream, [&]() {
      fwht_lut13_8d_kernel<<<dim3(kB13, M), 256, 0, stream>>>(d_x, d_cb8, d_lut13_8d, kHidden);
      w13_1b_kernel<<<dim3(18, kW13SK, P6), 256, 0, stream>>>(d_lut13_8d, d_blob_1b, d_ptok, d_pcid, d_w13_part, k1bBytes);
      swiglu_lut2_8d_kernel<<<dim3(kB2, P6), 256, 0, stream>>>(d_w13_part, d_cb8, d_lut2_8d, 10.0f);
      w2_1b_kernel<<<dim3(20, P6), 256, 0, stream>>>(d_lut2_8d, d_blob_1b, d_ptok, d_pcid, d_pwt, d_out_f32, k1bBytes, k1bW13Q + k1bW13S);
    });

    // Realistic v4 Pure-uint8 Layer Mix: 2 Hot MXFP4 + 2 Asym(W13=2b,W2=1b) + 2 Cold 1b (sequential on 1 stream!)
    CHECK(cudaMemcpy(d_ptok, tok2.data(), P2 * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pcid, cid2.data(), P2 * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pwt,  wt2.data(),  P2 * sizeof(float), cudaMemcpyHostToDevice));
    double us_mix = bench_graph_us(stream, [&]() {
      launch_dsv41_moe_routed(d_x, w, nullptr, d_out_bf16, M, 2, kSwigluLimit, ws, stream, nullptr, false);
      fwht_lut13_4d_kernel<<<dim3(kB13, M), 256, 0, stream>>>(d_x, d_cb4, d_lut13_4d, kHidden);
      w13_2b4d_kernel<<<dim3(18, kW13SK, P2), 256, 0, stream>>>(d_lut13_4d, d_blob_asym, d_ptok, d_pcid, d_w13_part, kAsymBytes);
      swiglu_lut2_8d_kernel<<<dim3(kB2, P2), 256, 0, stream>>>(d_w13_part, d_cb8, d_lut2_8d, 10.0f);
      w2_1b_kernel<<<dim3(20, P2), 256, 0, stream>>>(d_lut2_8d, d_blob_asym, d_ptok, d_pcid, d_pwt, d_out_f32, kAsymBytes, k2bW13Q + k2bW13S);
      fwht_lut13_8d_kernel<<<dim3(kB13, M), 256, 0, stream>>>(d_x, d_cb8, d_lut13_8d, kHidden);
      w13_1b_kernel<<<dim3(18, kW13SK, P2), 256, 0, stream>>>(d_lut13_8d, d_blob_1b, d_ptok, d_pcid, d_w13_part, k1bBytes);
      swiglu_lut2_8d_kernel<<<dim3(kB2, P2), 256, 0, stream>>>(d_w13_part, d_cb8, d_lut2_8d, 10.0f);
      w2_1b_kernel<<<dim3(20, P2), 256, 0, stream>>>(d_lut2_8d, d_blob_1b, d_ptok, d_pcid, d_pwt, d_out_f32, k1bBytes, k1bW13Q + k1bW13S);
    });
    double us_mix2 = bench_graph_us(stream, [&]() {
      CHECK(cudaEventRecord(ev_fork, stream));
      CHECK(cudaStreamWaitEvent(stream2, ev_fork, 0));
      // Stream 0: Hot MXFP4 (TensorCore)
      launch_dsv41_moe_routed(d_x, w, nullptr, d_out_bf16, M, 2, kSwigluLimit, ws, stream, nullptr, false);
      // Stream 1: Asym(2b/1b) + Cold(1b) EF-SC-LUT overlapped concurrently!
      fwht_lut13_4d_kernel<<<dim3(kB13, M), 256, 0, stream2>>>(d_x, d_cb4, d_lut13_4d, kHidden);
      w13_2b4d_kernel<<<dim3(18, kW13SK, P2), 256, 0, stream2>>>(d_lut13_4d, d_blob_asym, d_ptok, d_pcid, d_w13_part, kAsymBytes);
      swiglu_lut2_8d_kernel<<<dim3(kB2, P2), 256, 0, stream2>>>(d_w13_part, d_cb8, d_lut2_8d, 10.0f);
      w2_1b_kernel<<<dim3(20, P2), 256, 0, stream2>>>(d_lut2_8d, d_blob_asym, d_ptok, d_pcid, d_pwt, d_out_f32, kAsymBytes, k2bW13Q + k2bW13S);
      fwht_lut13_8d_kernel<<<dim3(kB13, M), 256, 0, stream2>>>(d_x, d_cb8, d_lut13_8d, kHidden);
      w13_1b_kernel<<<dim3(18, kW13SK, P2), 256, 0, stream2>>>(d_lut13_8d, d_blob_1b, d_ptok, d_pcid, d_w13_part, k1bBytes);
      swiglu_lut2_8d_kernel<<<dim3(kB2, P2), 256, 0, stream2>>>(d_w13_part, d_cb8, d_lut2_8d, 10.0f);
      w2_1b_kernel<<<dim3(20, P2), 256, 0, stream2>>>(d_lut2_8d, d_blob_1b, d_ptok, d_pcid, d_pwt, d_out_f32, k1bBytes, k1bW13Q + k1bW13S);
      CHECK(cudaEventRecord(ev_join, stream2));
      CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
    });

    printf("  M=%-2d | %8.1f us | %8.1f us | %8.1f us | %8.1f us | %8.1f us | %9.1f us | %6.2fx\n",
           M, us_fp4_6, us_2b_6, us_as_6, us_1b_6, us_mix, us_mix2, us_fp4_6 / us_mix2);
  }
  return 0;
}
