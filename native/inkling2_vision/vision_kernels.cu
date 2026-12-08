// SPDX-License-Identifier: Apache-2.0
// Hopper SM90 CUDA kernels for Inkling-2-Mini native vision encoder.
#include "vision_kernels.cuh"

#include <cmath>
#include <cstdint>

namespace umminfer::inkling2_vision {

namespace {

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 h2 = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float d[4],
                                                  const uint32_t a[4],
                                                  uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float smem[8]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    total = (lane < 8) ? smem[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ float gelu_exact_fp32(float x) {
  // Exact PyTorch F.gelu (approximate="none"): 0.5 * x * (1 + erf(x / sqrt(2)))
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// ---------------------------------------------------------------------------
// 1. Fused RGB uint8 -> pad(-1) -> rescale -> normalize -> patches [P, 1200]
// ---------------------------------------------------------------------------
__global__ void rgb_to_patches_bf16_kernel(
    const uint8_t* __restrict__ rgb_u8, int height, int width, int grid_h,
    int grid_w, float rescale, float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2, float pad_raw,
    __nv_bfloat16* __restrict__ patches_out) {
  const int p = blockIdx.x;
  const int tok = p >> 2;
  const int in_row = (p >> 1) & 1;
  const int in_col = p & 1;
  const int br = tok / grid_w;
  const int bc = tok % grid_w;
  const int row = br * 2 + in_row;
  const int col = bc * 2 + in_col;

  const int base_y = row * 20;
  const int base_x = col * 20;
  __nv_bfloat16* dst = patches_out + static_cast<size_t>(p) * 1200;

  for (int feat = threadIdx.x; feat < 1200; feat += blockDim.x) {
    const int c = feat % 3;
    const int pix = feat / 3;
    const int py = pix / 20;
    const int px = pix % 20;
    const int y = base_y + py;
    const int x = base_x + px;

    float raw = pad_raw;
    if (y < height && x < width) {
      raw = static_cast<float>(
          rgb_u8[(static_cast<size_t>(y) * width + x) * 3 + c]);
    }
    const float m = (c == 0) ? mean0 : ((c == 1) ? mean1 : mean2);
    const float istd = (c == 0) ? inv_std0 : ((c == 1) ? inv_std1 : inv_std2);
    const float scaled = __fmul_rn(raw, rescale);
    const float v = __fmul_rn(__fsub_rn(scaled, m), istd);
    dst[feat] = __float2bfloat16(v);
  }
}

__global__ void pixel_values_to_patches_bf16_kernel(
    const float* __restrict__ pixel_values,
    __nv_bfloat16* __restrict__ patches_out) {
  const int p = blockIdx.x;
  const int tok = p >> 2;
  const int ir = (p >> 1) & 1;
  const int ic = p & 1;
  const float* src_tile = pixel_values + static_cast<size_t>(tok) * 4800;
  __nv_bfloat16* dst = patches_out + static_cast<size_t>(p) * 1200;

  for (int feat = threadIdx.x; feat < 1200; feat += blockDim.x) {
    const int c = feat % 3;
    const int pix = feat / 3;
    const int py = pix / 20;
    const int px = pix % 20;
    const int ty = ir * 20 + py;
    const int tx = ic * 20 + px;
    dst[feat] = __float2bfloat16(src_tile[(ty * 40 + tx) * 3 + c]);
  }
}

// ---------------------------------------------------------------------------
// 2. Fused Bilinear PosEmb + CLS + Pre-LayerNorm + Layer0 LN1 (D = 1024)
// ---------------------------------------------------------------------------
__global__ void posemb_cls_pre_ln_and_ln1_kernel(
    const __nv_bfloat16* __restrict__ patch_emb,
    const __nv_bfloat16* __restrict__ pos_emb_table,
    const __nv_bfloat16* __restrict__ class_emb,
    const __nv_bfloat16* __restrict__ cls_pos_emb,
    const __nv_bfloat16* __restrict__ ln_pre_w,
    const __nv_bfloat16* __restrict__ ln_pre_b,
    const __nv_bfloat16* __restrict__ ln1_0_w,
    const __nv_bfloat16* __restrict__ ln1_0_b, int grid_h, int grid_w,
    float eps, __nv_bfloat16* __restrict__ hidden_out,
    __nv_bfloat16* __restrict__ norm_out) {
  constexpr int D = 1024;
  constexpr int kSide = 32;
  const int s = blockIdx.x;  // 0 = CLS, 1..num_patches = patches
  const int tid = threadIdx.x;  // 0..255, 4 elements per thread

  __shared__ float smem[8];

  float v[4];
  if (s == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = tid + i * 256;
      const float sum_f =
          __bfloat162float(class_emb[d]) + __bfloat162float(cls_pos_emb[d]);
      v[i] = __bfloat162float(__float2bfloat16(sum_f));
    }
  } else {
    const int p = s - 1;
    const int H_p = grid_h * 2;
    const int W_p = grid_w * 2;
    const int in_col = p & 1;
    const int in_row = (p >> 1) & 1;
    const int bc = (p >> 2) % grid_w;
    const int br = (p >> 2) / grid_w;
    const int row = br * 2 + in_row;
    const int col = bc * 2 + in_col;

    const float src_h =
        (static_cast<float>(row) + 0.5f) * static_cast<float>(kSide) /
            static_cast<float>(H_p) -
        0.5f;
    const float src_w =
        (static_cast<float>(col) + 0.5f) * static_cast<float>(kSide) /
            static_cast<float>(W_p) -
        0.5f;
    const float fh = floorf(src_h);
    const float fw = floorf(src_w);
    const int fh_i = static_cast<int>(fh);
    const int fw_i = static_cast<int>(fw);
    const int h0 = max(0, min(kSide - 1, fh_i));
    const int h1 = max(0, min(kSide - 1, fh_i + 1));
    const int w0 = max(0, min(kSide - 1, fw_i));
    const int w1 = max(0, min(kSide - 1, fw_i + 1));

    const float wh0 = fmaxf(0.0f, 1.0f - fabsf(src_h - fh));
    const float wh1 = fmaxf(0.0f, 1.0f - fabsf(src_h - (fh + 1.0f)));
    const float ww0 = fmaxf(0.0f, 1.0f - fabsf(src_w - fw));
    const float ww1 = fmaxf(0.0f, 1.0f - fabsf(src_w - (fw + 1.0f)));

    const __nv_bfloat16* p00 = pos_emb_table + static_cast<size_t>(h0 * kSide + w0) * D;
    const __nv_bfloat16* p01 = pos_emb_table + static_cast<size_t>(h0 * kSide + w1) * D;
    const __nv_bfloat16* p10 = pos_emb_table + static_cast<size_t>(h1 * kSide + w0) * D;
    const __nv_bfloat16* p11 = pos_emb_table + static_cast<size_t>(h1 * kSide + w1) * D;
    const float wt00 = wh0 * ww0;
    const float wt01 = wh0 * ww1;
    const float wt10 = wh1 * ww0;
    const float wt11 = wh1 * ww1;

    const __nv_bfloat16* pe = patch_emb + static_cast<size_t>(p) * D;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = tid + i * 256;
      const float pos_val = wt00 * __bfloat162float(p00[d]) +
                            wt01 * __bfloat162float(p01[d]) +
                            wt10 * __bfloat162float(p10[d]) +
                            wt11 * __bfloat162float(p11[d]);
      const float pos_bf = __bfloat162float(__float2bfloat16(pos_val));
      const float sum_f = __bfloat162float(pe[d]) + pos_bf;
      v[i] = __bfloat162float(__float2bfloat16(sum_f));
    }
  }

  // Pass 1: pre_layernorm
  float sum1 = v[0] + v[1] + v[2] + v[3];
  const float mean1 = block_reduce_sum_256(sum1, smem) * (1.0f / static_cast<float>(D));
  float var1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float diff = v[i] - mean1;
    var1 += diff * diff;
  }
  const float inv_std1 =
      rsqrtf(block_reduce_sum_256(var1, smem) * (1.0f / static_cast<float>(D)) + eps);

  __nv_bfloat16* h_dst = hidden_out + static_cast<size_t>(s) * D;
  float h_val[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = tid + i * 256;
    const float y = (v[i] - mean1) * inv_std1 * __bfloat162float(ln_pre_w[d]) +
                    __bfloat162float(ln_pre_b[d]);
    const __nv_bfloat16 y_bf = __float2bfloat16(y);
    h_dst[d] = y_bf;
    h_val[i] = __bfloat162float(y_bf);
  }

  // Pass 2: layer[0].ln_1 directly from registers
  float sum2 = h_val[0] + h_val[1] + h_val[2] + h_val[3];
  const float mean2 = block_reduce_sum_256(sum2, smem) * (1.0f / static_cast<float>(D));
  float var2 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float diff = h_val[i] - mean2;
    var2 += diff * diff;
  }
  const float inv_std2 =
      rsqrtf(block_reduce_sum_256(var2, smem) * (1.0f / static_cast<float>(D)) + eps);

  __nv_bfloat16* n_dst = norm_out + static_cast<size_t>(s) * D;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = tid + i * 256;
    const float y = (h_val[i] - mean2) * inv_std2 * __bfloat162float(ln1_0_w[d]) +
                    __bfloat162float(ln1_0_b[d]);
    n_dst[d] = __float2bfloat16(y);
  }
}

// ---------------------------------------------------------------------------
// 3. Precompute Axial 2D RoPE (cos, sin) [seq_len, 32]
// ---------------------------------------------------------------------------
__global__ void precompute_axial_rope_kernel(int grid_h, int grid_w,
                                             float rope_theta,
                                             float2* __restrict__ cos_sin) {
  const int s = blockIdx.x;
  const int j = threadIdx.x;  // 0..31
  if (s == 0) {
    cos_sin[j] = make_float2(1.0f, 0.0f);
    return;
  }
  const int p = s - 1;
  const int in_col = p & 1;
  const int in_row = (p >> 1) & 1;
  const int bc = (p >> 2) % grid_w;
  const int br = (p >> 2) / grid_w;
  const float pos_h = static_cast<float>(br * 2 + in_row + 1);
  const float pos_w = static_cast<float>(bc * 2 + in_col + 1);

  const int k = (j < 16) ? j : (j - 16);
  const float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * k) / 32.0f);
  const float angle = (j < 16 ? pos_w : pos_h) * inv_freq;
  float sv, cv;
  sincosf(angle, &sv, &cv);
  cos_sin[s * 32 + j] = make_float2(cv, sv);
}

// ---------------------------------------------------------------------------
// 4. In-place pairwise Axial 2D RoPE on Q and K of packed [seq_len, 3072]
//    (Bias already fused inside cuBLASLt epilogue; V is untouched!)
// ---------------------------------------------------------------------------
__global__ void qk_rope_inplace_kernel(
    __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ cos_sin) {
  const int s = blockIdx.x;
  const int tid = threadIdx.x;  // 0..511 (1 pair in Q + 1 pair in K)
  const int pair_idx = tid & 31;
  const float2 cs = cos_sin[s * 32 + pair_idx];

  auto* q_row =
      reinterpret_cast<__nv_bfloat162*>(qkv + static_cast<size_t>(s) * 3072);
  auto* k_row = q_row + 512;

  {
    const float2 q = __bfloat1622float2(q_row[tid]);
    const float r0 = q.x * cs.x - q.y * cs.y;
    const float r1 = q.y * cs.x + q.x * cs.y;
    q_row[tid] = __float22bfloat162_rn(make_float2(r0, r1));
  }
  {
    const float2 k = __bfloat1622float2(k_row[tid]);
    const float r0 = k.x * cs.x - k.y * cs.y;
    const float r1 = k.y * cs.x + k.x * cs.y;
    k_row[tid] = __float22bfloat162_rn(make_float2(r0, r1));
  }
}

// ---------------------------------------------------------------------------
// 5. Hopper SM90 Register-Tiled Tensor Core FlashAttention-2 (D = 64)
//    Br = 32, Bc = 64, 2 warps = 64 threads, mma.m16n8k16 BF16->FP32.
//    Fused kScale*log2(e) + exp2f (matches FlashAttention-2 exactly), zero S^2
//    materialization, Q pinned in registers, P stays in registers.
//    Br = 32 yields 208..608 CTAs for S=401..1201, saturating all Hopper SMs.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(64, 8) void vision_flash_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [seq_len, 3072]
    __nv_bfloat16* __restrict__ attn_out,   // [seq_len, 1024]
    int seq_len, int num_heads) {
  constexpr int kBr = 32;
  constexpr int kBc = 64;
  constexpr int kD = 64;
  constexpr int kStrideK = 72;   // 16-byte aligned, avoids bank conflicts
  constexpr int kStrideVT = 66;  // 33 32-bit banks -> zero bank conflicts
  // 1 / sqrt(64) * log2(e) = 0.125 * 1.4426950408889634074
  constexpr float kScaleLog2e = 0.18033688011112042592f;

  const int h = blockIdx.x;
  const int q_block = blockIdx.y;
  const int q_block_base = q_block * kBr;
  if (q_block_base >= seq_len) return;

  const int tid = threadIdx.x;     // 0..63 (2 warps)
  const int warp_id = tid >> 5;    // 0..1
  const int lane_id = tid & 31;
  const int gid = lane_id >> 2;    // 0..7
  const int tid_g = lane_id & 3;   // 0..3
  const int warp_row_base = warp_id * 16;

  const int hidden_size = num_heads * kD;  // 1024
  const int qkv_stride = hidden_size * 3;  // 3072
  const int q_head_off = h * kD;
  const int k_head_off = hidden_size + h * kD;
  const int v_head_off = hidden_size * 2 + h * kD;

  __shared__ __align__(16) __nv_bfloat16 sK[kBc][kStrideK];
  __shared__ __align__(16) __nv_bfloat16 sV_T[kD][kStrideVT];

  // Cooperative 128-bit load indices: 64 threads -> 8 rows x 8 vec8 (64 bf16)
  const int r_sub = tid >> 3;   // 0..7
  const int c_vec = tid & 7;    // 0..7
  const int d0 = c_vec * 8;

  // Step 1: Load Q tile [32, 64] via sK staging -> pin in registers q_reg[4][4]
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = it * 8 + r_sub;
    const int qr = q_block_base + r;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (qr < seq_len) {
      val = *reinterpret_cast<const uint4*>(
          qkv + static_cast<size_t>(qr) * qkv_stride + q_head_off + d0);
    }
    *reinterpret_cast<uint4*>(&sK[r][d0]) = val;
  }
  __syncthreads();

  uint32_t q_reg[4][4];
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    const int k0 = kt * 16;
    q_reg[kt][0] =
        *reinterpret_cast<const uint32_t*>(&sK[warp_row_base + gid][k0 + 2 * tid_g]);
    q_reg[kt][1] =
        *reinterpret_cast<const uint32_t*>(&sK[warp_row_base + gid + 8][k0 + 2 * tid_g]);
    q_reg[kt][2] =
        *reinterpret_cast<const uint32_t*>(&sK[warp_row_base + gid][k0 + 2 * tid_g + 8]);
    q_reg[kt][3] =
        *reinterpret_cast<const uint32_t*>(&sK[warp_row_base + gid + 8][k0 + 2 * tid_g + 8]);
  }
  __syncthreads();

  // Online softmax state (in log2 domain) & output accumulator
  float m_row0 = -INFINITY;
  float m_row1 = -INFINITY;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;
  float O_acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    O_acc[nt][0] = 0.0f;
    O_acc[nt][1] = 0.0f;
    O_acc[nt][2] = 0.0f;
    O_acc[nt][3] = 0.0f;
  }

  // Step 2: Stream over KV blocks [kv_base, kv_base + 64)
  for (int kv_base = 0; kv_base < seq_len; kv_base += kBc) {
    // Load K[64, 64] -> sK[64][72] and V[64, 64] -> transposed sV_T[64][66]
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int bc = it * 8 + r_sub;
      const int kvr = kv_base + bc;
      uint4 k_vec = make_uint4(0, 0, 0, 0);
      uint4 v_vec = make_uint4(0, 0, 0, 0);
      if (kvr < seq_len) {
        const __nv_bfloat16* row_ptr = qkv + static_cast<size_t>(kvr) * qkv_stride;
        k_vec = *reinterpret_cast<const uint4*>(row_ptr + k_head_off + d0);
        v_vec = *reinterpret_cast<const uint4*>(row_ptr + v_head_off + d0);
      }
      *reinterpret_cast<uint4*>(&sK[bc][d0]) = k_vec;

      const auto* v_bf = reinterpret_cast<const __nv_bfloat16*>(&v_vec);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sV_T[d0 + i][bc] = v_bf[i];
      }
    }
    __syncthreads();

    // GEMM 1: S = Q @ K^T ([16, 64] x [64, 64]^T -> [16, 64])
    float S_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      S_acc[nt][0] = 0.0f;
      S_acc[nt][1] = 0.0f;
      S_acc[nt][2] = 0.0f;
      S_acc[nt][3] = 0.0f;
    }
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int k0 = kt * 16;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int n0 = nt * 8;
        const uint32_t b0 =
            *reinterpret_cast<const uint32_t*>(&sK[n0 + gid][k0 + 2 * tid_g]);
        const uint32_t b1 =
            *reinterpret_cast<const uint32_t*>(&sK[n0 + gid][k0 + 2 * tid_g + 8]);
        mma_m16n8k16_bf16(S_acc[nt], q_reg[kt], b0, b1);
      }
    }

    // Online Softmax in log2 domain (single-instruction exp2f!)
    float m0 = -INFINITY;
    float m1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col0 = kv_base + nt * 8 + 2 * tid_g;
      const int col1 = col0 + 1;
      S_acc[nt][0] = (col0 < seq_len) ? (S_acc[nt][0] * kScaleLog2e) : -INFINITY;
      S_acc[nt][1] = (col1 < seq_len) ? (S_acc[nt][1] * kScaleLog2e) : -INFINITY;
      S_acc[nt][2] = (col0 < seq_len) ? (S_acc[nt][2] * kScaleLog2e) : -INFINITY;
      S_acc[nt][3] = (col1 < seq_len) ? (S_acc[nt][3] * kScaleLog2e) : -INFINITY;

      m0 = fmaxf(m0, fmaxf(S_acc[nt][0], S_acc[nt][1]));
      m1 = fmaxf(m1, fmaxf(S_acc[nt][2], S_acc[nt][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    const float m0_new = fmaxf(m_row0, m0);
    const float m1_new = fmaxf(m_row1, m1);
    const float alpha0 = (kv_base == 0) ? 0.0f : exp2f(m_row0 - m0_new);
    const float alpha1 = (kv_base == 0) ? 0.0f : exp2f(m_row1 - m1_new);
    m_row0 = m0_new;
    m_row1 = m1_new;
    l_row0 *= alpha0;
    l_row1 *= alpha1;

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      O_acc[nt][0] *= alpha0;
      O_acc[nt][1] *= alpha0;
      O_acc[nt][2] *= alpha1;
      O_acc[nt][3] *= alpha1;
    }

    // Exp2 & pack P directly into m16n8k16 A-fragments p_reg[4][4]
    uint32_t p_reg[4][4];
    float l0_blk = 0.0f;
    float l1_blk = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int nA = 2 * kt;
      const int nB = 2 * kt + 1;
      const int colA0 = kv_base + nA * 8 + 2 * tid_g;
      const int colA1 = colA0 + 1;
      const int colB0 = kv_base + nB * 8 + 2 * tid_g;
      const int colB1 = colB0 + 1;

      const float p0 = (colA0 < seq_len) ? exp2f(S_acc[nA][0] - m_row0) : 0.0f;
      const float p1 = (colA1 < seq_len) ? exp2f(S_acc[nA][1] - m_row0) : 0.0f;
      const float p2 = (colA0 < seq_len) ? exp2f(S_acc[nA][2] - m_row1) : 0.0f;
      const float p3 = (colA1 < seq_len) ? exp2f(S_acc[nA][3] - m_row1) : 0.0f;

      const float p4 = (colB0 < seq_len) ? exp2f(S_acc[nB][0] - m_row0) : 0.0f;
      const float p5 = (colB1 < seq_len) ? exp2f(S_acc[nB][1] - m_row0) : 0.0f;
      const float p6 = (colB0 < seq_len) ? exp2f(S_acc[nB][2] - m_row1) : 0.0f;
      const float p7 = (colB1 < seq_len) ? exp2f(S_acc[nB][3] - m_row1) : 0.0f;

      l0_blk += (p0 + p1 + p4 + p5);
      l1_blk += (p2 + p3 + p6 + p7);

      p_reg[kt][0] = pack_bf16x2(p0, p1);
      p_reg[kt][1] = pack_bf16x2(p2, p3);
      p_reg[kt][2] = pack_bf16x2(p4, p5);
      p_reg[kt][3] = pack_bf16x2(p6, p7);
    }
    l0_blk += __shfl_xor_sync(0xffffffff, l0_blk, 1);
    l0_blk += __shfl_xor_sync(0xffffffff, l0_blk, 2);
    l1_blk += __shfl_xor_sync(0xffffffff, l1_blk, 1);
    l1_blk += __shfl_xor_sync(0xffffffff, l1_blk, 2);
    l_row0 += l0_blk;
    l_row1 += l1_blk;

    // GEMM 2: O += P @ V ([16, 64] x [64, 64] -> [16, 64])
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int k0 = kt * 16;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int n0 = nt * 8;
        const uint32_t b0 =
            *reinterpret_cast<const uint32_t*>(&sV_T[n0 + gid][k0 + 2 * tid_g]);
        const uint32_t b1 =
            *reinterpret_cast<const uint32_t*>(&sV_T[n0 + gid][k0 + 2 * tid_g + 8]);
        mma_m16n8k16_bf16(O_acc[nt], p_reg[kt], b0, b1);
      }
    }
    __syncthreads();
  }

  // Step 3: Normalize and store BF16 output directly to attn_out [seq_len, 1024]
  const float inv_l0 = 1.0f / l_row0;
  const float inv_l1 = 1.0f / l_row1;
  const int r0 = q_block_base + warp_row_base + gid;
  const int r1 = r0 + 8;

#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int d_col = h * kD + nt * 8 + 2 * tid_g;
    if (r0 < seq_len) {
      *reinterpret_cast<uint32_t*>(
          attn_out + static_cast<size_t>(r0) * hidden_size + d_col) =
          pack_bf16x2(O_acc[nt][0] * inv_l0, O_acc[nt][1] * inv_l0);
    }
    if (r1 < seq_len) {
      *reinterpret_cast<uint32_t*>(
          attn_out + static_cast<size_t>(r1) * hidden_size + d_col) =
          pack_bf16x2(O_acc[nt][2] * inv_l1, O_acc[nt][3] * inv_l1);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Fused LayerScale + Residual + Next LayerNorm (D = 1024; bias fused in GEMM)
// ---------------------------------------------------------------------------
__global__ void fused_ls_residual_ln_kernel(
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ ls_gamma,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b, float eps,
    __nv_bfloat16* __restrict__ norm_out) {
  constexpr int D = 1024;
  const int s = blockIdx.x;
  const int tid = threadIdx.x;  // 0..255, 4 elements per thread

  const __nv_bfloat16* p_row = proj + static_cast<size_t>(s) * D;
  __nv_bfloat16* r_row = residual + static_cast<size_t>(s) * D;

  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = tid + i * 256;
    const float scaled =
        __bfloat162float(ls_gamma[d]) * __bfloat162float(p_row[d]);
    const float scaled_bf = __bfloat162float(__float2bfloat16(scaled));
    const float updated = __bfloat162float(r_row[d]) + scaled_bf;
    const __nv_bfloat16 u_bf = __float2bfloat16(updated);
    r_row[d] = u_bf;
    x[i] = __bfloat162float(u_bf);
  }

  if (ln_w == nullptr || norm_out == nullptr) return;

  __shared__ float smem[8];
  const float mean =
      block_reduce_sum_256(x[0] + x[1] + x[2] + x[3], smem) *
      (1.0f / static_cast<float>(D));
  float var = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float diff = x[i] - mean;
    var += diff * diff;
  }
  const float inv_std =
      rsqrtf(block_reduce_sum_256(var, smem) * (1.0f / static_cast<float>(D)) + eps);

  __nv_bfloat16* n_row = norm_out + static_cast<size_t>(s) * D;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = tid + i * 256;
    const float y = (x[i] - mean) * inv_std * __bfloat162float(ln_w[d]) +
                    __bfloat162float(ln_b[d]);
    n_row[d] = __float2bfloat16(y);
  }
}

// ---------------------------------------------------------------------------
// 7. Exact GELU (erf) In-Place (bias already fused in cuBLASLt epilogue)
// ---------------------------------------------------------------------------
__global__ void gelu_inplace_kernel(__nv_bfloat16* __restrict__ x,
                                    int total_pairs) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) return;

  auto* x2 = reinterpret_cast<__nv_bfloat162*>(x);
  float2 v = __bfloat1622float2(x2[idx]);
  v.x = gelu_exact_fp32(v.x);
  v.y = gelu_exact_fp32(v.y);
  x2[idx] = __float22bfloat162_rn(v);
}

// ---------------------------------------------------------------------------
// 8. Dynamic Per-Tensor BF16 -> FP8 E4M3 Quantization (zero host sync)
// ---------------------------------------------------------------------------
__global__ void bf16_amax_kernel(const __nv_bfloat16* __restrict__ src,
                                 float* __restrict__ amax_out, int numel) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  float local_max = 0.0f;
  const int n2 = numel >> 1;
  const auto* src2 = reinterpret_cast<const __nv_bfloat162*>(src);
  for (int i = tid; i < n2; i += stride) {
    float2 v = __bfloat1622float2(src2[i]);
    local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
  }
  local_max = warp_reduce_max(local_max);
  __shared__ float smem[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float m = (lane < 8) ? smem[lane] : 0.0f;
    m = warp_reduce_max(m);
    if (lane == 0 && m > 0.0f) {
      // Non-negative IEEE-754 floats preserve order under int32 atomicMax.
      atomicMax(reinterpret_cast<int*>(amax_out), __float_as_int(m));
    }
  }
}

__global__ void bf16_to_fp8_quant_kernel(const __nv_bfloat16* __restrict__ src,
                                         __nv_fp8_e4m3* __restrict__ dst,
                                         const float* __restrict__ amax_in,
                                         float* __restrict__ scale_out,
                                         int numel) {
  const float amax = *amax_in;
  const float scale = fmaxf(amax, 1e-12f) / 448.0f;
  const float inv_scale = 1.0f / scale;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *scale_out = scale;
  }
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int n2 = numel >> 1;
  if (idx < n2) {
    const auto* src2 = reinterpret_cast<const __nv_bfloat162*>(src);
    float2 v = __bfloat1622float2(src2[idx]);
    dst[2 * idx] = __nv_fp8_e4m3(v.x * inv_scale);
    dst[2 * idx + 1] = __nv_fp8_e4m3(v.y * inv_scale);
  }
}

__global__ void bf16_to_fp32_kernel(const __nv_bfloat16* __restrict__ src,
                                    float* __restrict__ dst, int numel) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < numel) {
    dst[idx] = __bfloat162float(src[idx]);
  }
}

}  // namespace

void launch_rgb_to_patches_bf16(const uint8_t* rgb_u8_dev, int height,
                                int width, int grid_h, int grid_w,
                                float rescale_factor, float mean0, float mean1,
                                float mean2, float std0, float std1, float std2,
                                float pad_value_raw,
                                __nv_bfloat16* patches_out_dev,
                                cudaStream_t stream) {
  const int num_patches = grid_h * grid_w * 4;
  rgb_to_patches_bf16_kernel<<<num_patches, 256, 0, stream>>>(
      rgb_u8_dev, height, width, grid_h, grid_w, rescale_factor, mean0, mean1,
      mean2, 1.0f / std0, 1.0f / std1, 1.0f / std2, pad_value_raw,
      patches_out_dev);
}

void launch_pixel_values_to_patches_bf16(const float* pixel_values_dev,
                                         int num_tokens,
                                         __nv_bfloat16* patches_out_dev,
                                         cudaStream_t stream) {
  const int num_patches = num_tokens * 4;
  pixel_values_to_patches_bf16_kernel<<<num_patches, 256, 0, stream>>>(
      pixel_values_dev, patches_out_dev);
}

void launch_posemb_cls_pre_ln_and_ln1(
    const __nv_bfloat16* patch_emb, const __nv_bfloat16* pos_emb_table,
    const __nv_bfloat16* class_emb, const __nv_bfloat16* cls_pos_emb,
    const __nv_bfloat16* ln_pre_w, const __nv_bfloat16* ln_pre_b,
    const __nv_bfloat16* ln1_0_w, const __nv_bfloat16* ln1_0_b, int grid_h,
    int grid_w, float eps, __nv_bfloat16* hidden_states_out,
    __nv_bfloat16* norm_out, cudaStream_t stream) {
  const int seq_len = grid_h * grid_w * 4 + 1;
  posemb_cls_pre_ln_and_ln1_kernel<<<seq_len, 256, 0, stream>>>(
      patch_emb, pos_emb_table, class_emb, cls_pos_emb, ln_pre_w, ln_pre_b,
      ln1_0_w, ln1_0_b, grid_h, grid_w, eps, hidden_states_out, norm_out);
}

void launch_precompute_axial_rope(int grid_h, int grid_w, float rope_theta,
                                  float2* cos_sin_out, cudaStream_t stream) {
  const int seq_len = grid_h * grid_w * 4 + 1;
  precompute_axial_rope_kernel<<<seq_len, 32, 0, stream>>>(
      grid_h, grid_w, rope_theta, cos_sin_out);
}

void launch_qk_rope_inplace(__nv_bfloat16* qkv, const float2* cos_sin,
                            int seq_len, cudaStream_t stream) {
  qk_rope_inplace_kernel<<<seq_len, 512, 0, stream>>>(qkv, cos_sin);
}

void launch_vision_flash_attn_bf16(const __nv_bfloat16* qkv,
                                   __nv_bfloat16* attn_out, int seq_len,
                                   int num_heads, cudaStream_t stream) {
  dim3 grid(num_heads, (seq_len + 31) / 32);
  vision_flash_attn_bf16_kernel<<<grid, 64, 0, stream>>>(qkv, attn_out, seq_len,
                                                         num_heads);
}

void launch_fused_ls_residual_ln(
    const __nv_bfloat16* proj, const __nv_bfloat16* ls_gamma,
    __nv_bfloat16* residual, const __nv_bfloat16* ln_w,
    const __nv_bfloat16* ln_b, float eps, __nv_bfloat16* norm_out, int seq_len,
    cudaStream_t stream) {
  fused_ls_residual_ln_kernel<<<seq_len, 256, 0, stream>>>(
      proj, ls_gamma, residual, ln_w, ln_b, eps, norm_out);
}

void launch_gelu_inplace(__nv_bfloat16* x, int rows, int cols,
                         cudaStream_t stream) {
  const int total_pairs = rows * (cols >> 1);
  const int threads = 256;
  const int blocks = (total_pairs + threads - 1) / threads;
  gelu_inplace_kernel<<<blocks, threads, 0, stream>>>(x, total_pairs);
}

void launch_bf16_to_fp8_e4m3_dynamic(const __nv_bfloat16* src,
                                     __nv_fp8_e4m3* dst,
                                     float* amax_scratch_dev,
                                     float* scale_out_dev, int numel,
                                     cudaStream_t stream) {
  cudaMemsetAsync(amax_scratch_dev, 0, sizeof(float), stream);
  const int n2 = numel >> 1;
  const int reduce_blocks = min(256, (n2 + 255) / 256);
  bf16_amax_kernel<<<reduce_blocks, 256, 0, stream>>>(src, amax_scratch_dev,
                                                      numel);
  const int quant_blocks = (n2 + 255) / 256;
  bf16_to_fp8_quant_kernel<<<quant_blocks, 256, 0, stream>>>(
      src, dst, amax_scratch_dev, scale_out_dev, numel);
}

void launch_bf16_to_fp32(const __nv_bfloat16* src, float* dst, int numel,
                         cudaStream_t stream) {
  const int blocks = (numel + 255) / 256;
  bf16_to_fp32_kernel<<<blocks, 256, 0, stream>>>(src, dst, numel);
}

}  // namespace umminfer::inkling2_vision
