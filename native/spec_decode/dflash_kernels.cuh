// SPDX-License-Identifier: Apache-2.0
//
// dflash_kernels.cuh — device-side helpers and launcher declarations for the
// pure-CUDA speculative decoding kernels. All kernels are CUDA-Graph
// capturable: no host sync, no allocation, no D2H inside a launch.

#ifndef UMM_SPEC_DECODE_DFLASH_KERNELS_CUH
#define UMM_SPEC_DECODE_DFLASH_KERNELS_CUH

#include "spec_decode.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace umm::spec {

// Launch the device prepare kernel: mask rejected context suffix rows to
// kPadSlotId and pack each query block as [bonus|anchor, MASK*(K-1)].
void launch_dflash_prepare_inputs(const SpecShape& shape,
                                   const SpecStepConfig& cfg, SpecPtrs& p,
                                   cudaStream_t stream);

// Launch the DFlash2 sequential Top-K candidate walk and the realized-logits
// cache scatter. Exact structural port of _selector_walk_kernel plus
// _cache_draft_logits_kernel.
void launch_dflash2_candidate_walk(const SpecShape& shape,
                                   const SpecStepConfig& cfg, SpecPtrs& p,
                                   cudaStream_t stream);

// Launch the single-block-per-request rejection sampler: greedy T=0 or
// Leviathan/Chen T>0 acceptance plus stable residual resample, updating
// DeviceSpecState counters and bonus token in this kernel.
void launch_spec_rejection_sample(const SpecShape& shape,
                                  const SpecStepConfig& cfg, SpecPtrs& p,
                                  cudaStream_t stream);

// Launch the device commit kernel: token-history ring append, EOS/max-token
// stop check, lease decrement and epoch advance.
void launch_spec_post_update_and_commit(const SpecShape& shape,
                                        const SpecStepConfig& cfg, SpecPtrs& p,
                                        cudaStream_t stream);

namespace dev {

// Fast warp reductions. The pair combine is associative for (max value,
// smallest index), so any reduction order yields the same winning token.
__device__ inline float warp_max(float x) {
  for (int o = 16; o > 0; o >>= 1)
    x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, o));
  return x;
}

__device__ inline void warp_argmax(float& v, int& i) {
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, v, o);
    int oi = __shfl_down_sync(0xffffffffu, i, o);
    if (ov > v || (ov == v && oi < i)) {
      v = ov;
      i = oi;
    }
  }
}

// Block-wide max. Max is exact/order-independent, so the result matches a
// sequential CPU scan bit-for-bit. Returns the value to every thread.
__device__ inline float block_max(float x, float* sm) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  x = warp_max(x);
  if ((tid & 31) == 0) sm[wid] = x;
  __syncthreads();
  float m = (tid < 4) ? sm[tid] : -INFINITY;
  m = warp_max(m);
  if (tid == 0) sm[0] = m;
  __syncthreads();
  return sm[0];
}

// Block-wide argmax over per-thread (value,index) pairs. Ties keep the
// smallest index. Returns the winning index to every thread.
__device__ inline int block_argmax(float v, int idx, float* smf, int* smi) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  warp_argmax(v, idx);
  if ((tid & 31) == 0) {
    smf[wid] = v;
    smi[wid] = idx;
  }
  __syncthreads();
  float fv = (tid < 4) ? smf[tid] : -INFINITY;
  int fi = (tid < 4) ? smi[tid] : INT32_MAX;
  warp_argmax(fv, fi);
  if (tid == 0) {
    smf[0] = fv;
    smi[0] = fi;
  }
  __syncthreads();
  return smi[0];
}

// Parallel pairwise sum over sm[0..N-1]. The stage association is identical
// to spec_tree_add<N> in the CPU reference, so the sum is bitwise equal.
template <int N>
__device__ inline void block_tree_add(float* sm) {
  for (int d = N >> 1; d > 0; d >>= 1) {
    if (threadIdx.x < d) sm[threadIdx.x] = sm[threadIdx.x] + sm[threadIdx.x + d];
    __syncthreads();
  }
}

// Block log-sum-exp over x[0..V). All kReduceLanes threads must call it
// together. The lane strided partials and the pairwise tree mirror
// spec_lse_cpu exactly.
__device__ inline float block_lse(const float* x, int V, float temp,
                                   float* smf) {
  const int t = threadIdx.x;
  float m = -INFINITY;
  for (int i = t; i < V; i += kReduceLanes) {
    float z = x[i] / temp;
    if (z > m) m = z;
  }
  const float M = block_max(m, smf);

  float s = 0.0f;
  for (int i = t; i < V; i += kReduceLanes) {
    float z = x[i] / temp;
    s += spec_expf(z - M);
  }
  smf[t] = s;
  __syncthreads();
  block_tree_add<kReduceLanes>(smf);
  return M + spec_logf(smf[0]);
}

// Plain argmax over raw logits; smallest index wins ties.
__device__ inline int block_argmax_raw(const float* x, int V, float* smf,
                                       int* smi) {
  const int t = threadIdx.x;
  float best = -INFINITY;
  int idx = INT32_MAX;
  for (int i = t; i < V; i += kReduceLanes) {
    if (x[i] > best) {
      best = x[i];
      idx = i;
    }
  }
  return block_argmax(best, idx, smf, smi);
}

// Gumbel-max argmax over residual logits (p-q) for a rejected row.
__device__ inline int block_residual_argmax(
    const float* target, const float* draft, int V, float lse_t, float lse_q,
    float temp, uint64_t seed, int64_t pos, int rejected_token,
    bool has_draft_logits, float* smf, int* smi) {
  const int t = threadIdx.x;
  float best = -INFINITY;
  int idx = INT32_MAX;
  for (int x = t; x < V; x += kReduceLanes) {
    float qx = has_draft_logits ? draft[x] : 0.0f;
    float score = spec_residual_gumbel_score(
        target[x], qx, lse_t, lse_q, temp, seed, pos, x, rejected_token,
        has_draft_logits);
    if (score > best) {
      best = score;
      idx = x;
    }
  }
  return block_argmax(best, idx, smf, smi);
}

// Gumbel-max argmax over a target row for the bonus token.
__device__ inline int block_target_gumbel_argmax(const float* x, int V,
                                                 float temp, uint64_t seed,
                                                 int64_t pos, float* smf,
                                                 int* smi) {
  const int t = threadIdx.x;
  float best = -INFINITY;
  int idx = INT32_MAX;
  for (int i = t; i < V; i += kReduceLanes) {
    float score = spec_target_gumbel_score(x[i], temp, seed, pos, i);
    if (score > best) {
      best = score;
      idx = i;
    }
  }
  return block_argmax(best, idx, smf, smi);
}

} // namespace dev
} // namespace umm::spec

#endif // UMM_SPEC_DECODE_DFLASH_KERNELS_CUH
