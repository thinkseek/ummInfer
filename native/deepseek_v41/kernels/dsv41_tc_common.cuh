// SPDX-License-Identifier: Apache-2.0
//
// Shared Hopper SM90 PTX and TensorCore building blocks for DeepSeek-V4.1-Flash.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace umminfer::dsv41::kernels {

using bf16 = __nv_bfloat16;

// ---- Hopper SM90 Programmatic Dependent Launch (PDL) ------------------------

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// ---- Streaming & cache-controlled global loads/stores -----------------------

__device__ __forceinline__ uint4 ldg_stream_u4(const uint4* ptr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
#else
  v = __ldg(ptr);
#endif
  return v;
}

__device__ __forceinline__ uint2 ldg_nc_u2(const uint2* ptr) {
  return __ldg(ptr);
}

__device__ __forceinline__ uint4 ldg_cg_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 ldg_cg_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float ldg_cg_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ int ldg_cg_s32(const int* ptr) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ldg_cg_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint8_t ldg_cg_u8(const uint8_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
}

__device__ __forceinline__ int64_t ldg_cg_s64(const int64_t* ptr) {
  int64_t v;
  asm volatile("ld.global.cg.s64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;"
               :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;"
               :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint4 ld_volatile_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(v) : "l"(p) : "memory");
  return v;
}

// ---- Exact low-precision conversions & TensorCore MMAs ----------------------

// Exact UE8M0 byte -> FP32 power-of-two (2^(byte - 127), 0 -> 0.0f).
__device__ __forceinline__ float e8m0_to_float(uint8_t byte) {
  return __uint_as_float(static_cast<uint32_t>(byte) << 23);
}

// Eight packed UE8M0 bytes (uint2) -> two float4s.
__device__ __forceinline__ void e8m0x8_to_float(uint2 s, float4 (&f)[2]) {
  f[0] = make_float4(e8m0_to_float(s.x & 0xFFu),
                     e8m0_to_float((s.x >> 8) & 0xFFu),
                     e8m0_to_float((s.x >> 16) & 0xFFu),
                     e8m0_to_float((s.x >> 24) & 0xFFu));
  f[1] = make_float4(e8m0_to_float(s.y & 0xFFu),
                     e8m0_to_float((s.y >> 8) & 0xFFu),
                     e8m0_to_float((s.y >> 16) & 0xFFu),
                     e8m0_to_float((s.y >> 24) & 0xFFu));
}

// Eight packed Humming W4A8 fused-E8M0 bytes (b in 1..12 -> 2^b; Humming
// fused_dequant produces 2^(b-6) and epilogue_arith applies kExpOffset.x=6
// (+2^6), so effective scale is 2^b * ws2 = 2^(s_orig - 127) with
// ws2 = 2^(s_min_new - 128)).
__device__ __forceinline__ float e8m0_shifted_to_float(uint8_t byte) {
  return __uint_as_float((static_cast<uint32_t>(byte) + 127u) << 23);
}

__device__ __forceinline__ void e8m0x8_shifted_to_float(uint2 s,
                                                        float4 (&f)[2]) {
  f[0] = make_float4(e8m0_shifted_to_float(s.x & 0xFFu),
                     e8m0_shifted_to_float((s.x >> 8) & 0xFFu),
                     e8m0_shifted_to_float((s.x >> 16) & 0xFFu),
                     e8m0_shifted_to_float((s.x >> 24) & 0xFFu));
  f[1] = make_float4(e8m0_shifted_to_float(s.y & 0xFFu),
                     e8m0_shifted_to_float((s.y >> 8) & 0xFFu),
                     e8m0_shifted_to_float((s.y >> 16) & 0xFFu),
                     e8m0_shifted_to_float((s.y >> 24) & 0xFFu));
}

// Un-interleave Humming W4A8 interleave_mode=2 sign bits (bit 3 of each nibble)
// from [c0,c4,c1,c5,c2,c6,c3,c7] back to [c0,c1,c2,c3,c4,c5,c6,c7].
__device__ __forceinline__ uint32_t uninterleave_w4a8_sign(uint32_t q) {
  const uint32_t mag = q & 0x77777777u;
  const uint32_t s = q & 0x88888888u;
  const uint32_t s_out =
      (s & 0x80000008u) |
      ((s & 0x00000800u) >> 4) | ((s & 0x00080000u) >> 8) |
      ((s & 0x08000000u) >> 12) | ((s & 0x00000080u) << 12) |
      ((s & 0x00008000u) << 8) | ((s & 0x00800000u) << 4);
  return mag | s_out;
}

// Exact SM90 E4M3x2 -> FP16x2 (1 PTX instruction).
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t raw2) {
  uint32_t out;
  asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw2));
  return out;
}

// Exact SM90 4 floats -> 4 packed E4M3 bytes (RN, satfinite).
__device__ __forceinline__ uint32_t cvt_f32x4_to_e4m3x4(float a, float b,
                                                        float c, float d) {
  uint32_t out;
  asm volatile(
      "{ .reg .b16 lo, hi; "
      "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1; "
      "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3; "
      "  mov.b32 %0, {lo, hi}; }"
      : "=r"(out)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return out;
}

// Exact SM90 2 floats -> packed BF16x2 (RN).
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;"
               : "=r"(out)
               : "f"(lo), "f"(hi));
  return out;
}

// Exact 6-instruction E2M1x8 -> 4 x FP16x2 register unpack (outputs val * 2^-14).
// Nibble layout in q: [n0, n1, n2, n3, n4, n5, n6, n7] ->
//   a[0] = (n0, n4), a[1] = (n2, n6), a[2] = (n1, n5), a[3] = (n3, n7).
__device__ __forceinline__ void dequant_e2m1(uint32_t q, uint32_t (&a)[4]) {
  const uint32_t even = ((q << 1) & 0x0E0E0E0Eu) | ((q << 4) & 0x80808080u);
  const uint32_t odd  = ((q >> 3) & 0x0E0E0E0Eu) | (q & 0x80808080u);
  a[0] = __byte_perm(even, 0u, 0x2404);
  a[1] = even & 0xFF00FF00u;
  a[2] = __byte_perm(odd, 0u, 0x2404);
  a[3] = odd & 0xFF00FF00u;
}

// Exact SM90 cp.async 16-byte global -> shared helpers (bypasses L1, 256B L2).
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr,
                                               const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
               :: "r"(smem_addr), "l"(gmem_ptr)
               : "memory");
#else
  *reinterpret_cast<uint4*>(smem_ptr) =
      *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(kPending) : "memory");
#endif
}

// Exact FP16 m16n8k16 TensorCore MMA with FP32 accumulator.
__device__ __forceinline__ void mma_m16n8k16_f16(float (&c)[4],
                                                 const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact BF16 m16n8k16 TensorCore MMA with FP32 accumulator.
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&c)[4],
                                                  const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact SM90 FP8 E4M3 m16n8k32 TensorCore MMA with FP32 accumulator.
__device__ __forceinline__ void mma_m16n8k32_e4m3(float (&c)[4],
                                                  const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ---- Warp reductions & deterministic CTA barrier ----------------------------

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  return v;
}

// Returns true for the last CTA to arrive in a group of `expected` CTAs,
// automatically resetting `*counter = 0` for CUDA-graph replay safety.
__device__ __forceinline__ bool arrive_last_cta(int* counter, int expected) {
  __shared__ int is_last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    is_last = (atomicAdd(counter, 1) == expected - 1);
    if (is_last) *counter = 0;
  }
  __syncthreads();
  if (is_last) __threadfence();
  return is_last != 0;
}

// ---- BF16 -> power-of-two scaled FP16 activation staging (M <= 8) -----------

// Padded stride (33 uint4s = 132 banks = 4 mod 32) eliminates 8-way SMEM bank
// conflicts in stage_token_slabs_m8 while keeping x_slab_m8 0-conflict uint4!
constexpr int kXSlabStride = 33;

// Read activation fragment {b0, b1} for 16-wide K slab s in xs layout.
__device__ __forceinline__ uint2 x_slab_m8(const uint4* xs, int s, int lane) {
  const uint4 v = xs[(s >> 1) * kXSlabStride + lane];
  return (s & 1) ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
}

// Stage one token row [0, num_slabs * 16) BF16 -> exact power-of-two scaled
// FP16 m16n8k16 B-fragments in xs[num_slabs / 2][kXSlabStride].
// Called by warp = token (0..7). Returns inv_scale = 2^-sigma.
__device__ __forceinline__ float stage_token_slabs_m8(
    uint4* xs, int num_slabs, int token, bool valid,
    const bf16* __restrict__ row_ptr) {
  const int lane = threadIdx.x & 31;
  const int k_len = num_slabs * 16;
  float amax = 0.f;
  if (valid) {
    for (int k = lane * 8; k < k_len; k += 256) {
      const uint4 raw = ldg_cg_u4(reinterpret_cast<const uint4*>(row_ptr + k));
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
  }
  amax = warp_max_f32(amax);
  // amax * 2^sigma lands in [2^14, 2^15) so all BF16 mantissa bits stay exact.
  int sigma = 0;
  if (amax > 0.f) {
    sigma = 14 - (static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127);
    sigma = max(-60, min(60, sigma));
  }
  const float up = __uint_as_float(static_cast<uint32_t>(127 + sigma) << 23);
  uint32_t* xw = reinterpret_cast<uint32_t*>(xs);
  for (int k = lane * 8; k < k_len; k += 256) {
    float v[8];
    if (valid) {
      const uint4 raw = ldg_cg_u4(reinterpret_cast<const uint4*>(row_ptr + k));
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = 0.f;
    }
    const int s = k >> 4;
    const int hi = (k >> 3) & 1;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const __half2 h2 = __floats2half2_rn(v[2 * c] * up, v[2 * c + 1] * up);
      const int idx =
          ((s >> 1) * kXSlabStride + token * 4 + c) * 4 + (s & 1) * 2 + hi;
      xw[idx] = *reinterpret_cast<const uint32_t*>(&h2);
    }
  }
  return __uint_as_float(static_cast<uint32_t>(127 - sigma) << 23);
}

// Wave 167: Stage one token row [0, num_slabs * 16) BF16 -> contiguous 4-wide
// FP16 quads matching Humming kdiv=32 MXFP4 weight layout (c=0..3 owns
// [4c..4c+3] in slab 2g and [4c+16..4c+19] in slab 2g+1). Exact lossless FP16.
__device__ __forceinline__ float stage_token_slabs_k32_m8(
    uint4* xs, int num_slabs, int token, bool valid,
    const bf16* __restrict__ row_ptr) {
  const int lane = threadIdx.x & 31;
  const int k_len = num_slabs * 16;
  float amax = 0.f;
  if (valid) {
    for (int k = lane * 8; k < k_len; k += 256) {
      const uint4 raw = ldg_cg_u4(reinterpret_cast<const uint4*>(row_ptr + k));
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
  }
  amax = warp_max_f32(amax);
  int sigma = 0;
  if (amax > 0.f) {
    sigma = 14 - (static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127);
    sigma = max(-60, min(60, sigma));
  }
  const float up = __uint_as_float(static_cast<uint32_t>(127 + sigma) << 23);
  uint32_t* xw = reinterpret_cast<uint32_t*>(xs);
  for (int k = lane * 8; k < k_len; k += 256) {
    float v[8];
    if (valid) {
      const uint4 raw = ldg_cg_u4(reinterpret_cast<const uint4*>(row_ptr + k));
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = 0.f;
    }
    const int s = k >> 4;
    const int half8 = (k >> 3) & 1;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int c = half8 * 2 + q;
      const __half2 h0 = __floats2half2_rn(v[4 * q + 0] * up, v[4 * q + 1] * up);
      const __half2 h1 = __floats2half2_rn(v[4 * q + 2] * up, v[4 * q + 3] * up);
      const int base =
          ((s >> 1) * kXSlabStride + token * 4 + c) * 4 + (s & 1) * 2;
      xw[base + 0] = *reinterpret_cast<const uint32_t*>(&h0);
      xw[base + 1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
  }
  return __uint_as_float(static_cast<uint32_t>(127 - sigma) << 23);
}

// BF16 negative-zero sanitizer (for Lamport all-reduce sentinel 0x8000).
__device__ __forceinline__ uint32_t sanitize_bf16x2(uint32_t w) {
  if ((w & 0xFFFFu) == 0x8000u) w &= 0xFFFF0000u;
  if ((w >> 16) == 0x8000u) w &= 0x0000FFFFu;
  return w;
}

__device__ __forceinline__ uint4 sanitize_bf16x8(uint4 x) {
  x.x = sanitize_bf16x2(x.x);
  x.y = sanitize_bf16x2(x.y);
  x.z = sanitize_bf16x2(x.z);
  x.w = sanitize_bf16x2(x.w);
  return x;
}

// Launch helper with Hopper PDL attribute enabled.
template <typename KernelFn, typename... Args>
inline cudaError_t launch_pdl(KernelFn kernel, dim3 grid, dim3 block,
                              size_t smem_bytes, cudaStream_t stream,
                              bool enable_pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr = {};
  if (enable_pdl) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace umminfer::dsv41::kernels
