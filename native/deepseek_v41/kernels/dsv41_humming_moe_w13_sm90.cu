// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA Hopper SM90 Humming 0.1.18 FP8 WGMMA MXFP4 W4A8 MoE W13 kernel
// (DeepSeek-V4.1 TP=4: N=1152, K=5120, E=384, BM=16, BN=128, BK=128, 3 stages,
// 3 CTAs/SM, Stream-K, 128 threads, NO-TMA, fused E8M0 + DynamicToken FP8).
#include "dsv41_humming_moe_sm90.cuh"

#include <cuda.h>
#include <atomic>

#define HUMMING_SM_VERSION 90
#define HUMMING_SHAPE_N 1152
#define HUMMING_SHAPE_K 5120
#define HUMMING_PAD_SHAPE_N 0
#define HUMMING_PAD_SHAPE_K 0
#define HUMMING_NUM_EXPERTS 384
#define HUMMING_INPUT_SCALE_GROUP_SIZE 0
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE 32
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE_N 0
#define HUMMING_USE_INT_WEIGHT_SCALE 0
#define HUMMING_USE_FUSED_E8M0_SCALE 1
#define HUMMING_HAS_ZERO_POINT 0
#define HUMMING_IS_FP_ZERO_POINT 0
#define HUMMING_HAS_BIAS 0
#define HUMMING_USE_PACKED_K_LAYOUT 0
#define HUMMING_IS_CHANNEL_WEIGHT_SCALE 0
#define HUMMING_IS_BLOCK_WEIGHT_SCALE 0
#define HUMMING_IS_GROUP_WEIGHT_SCALE 1
#define HUMMING_IS_TENSOR_WEIGHT_SCALE 0
#define HUMMING_IS_CHANNEL_WEIGHT_SCALE_2 0
#define HUMMING_IS_TENSOR_WEIGHT_SCALE_2 1
#define HUMMING_HAS_CHANNEL_WEIGHT_SCALE 0
#define HUMMING_HAS_TENSOR_WEIGHT_SCALE 1
#define HUMMING_HAS_INPUT_SCALE 1
#define HUMMING_HAS_INPUT_SCALE_2 0
#define HUMMING_IS_GROUP_INPUT_SCALE 0
#define HUMMING_IS_TOKEN_INPUT_SCALE 1
#define HUMMING_IS_TENSOR_INPUT_SCALE 0
#define HUMMING_IS_TOKEN_INPUT_SCALE_2 0
#define HUMMING_IS_TENSOR_INPUT_SCALE_2 0
#define HUMMING_USE_RAW_WEIGHT 0
#define HUMMING_USE_FLAT_WEIGHT 0
#define HUMMING_USE_LDMATRIX_DEQUANT 0
#define HUMMING_USE_NATIVE_DEQUANT 0
#define HUMMING_USE_BLOCK_SCALED_MMA 0
#define HUMMING_MMA_SCALE_GROUP_SIZE 32

#define HUMMING_USE_F16_ACCUM 0
#define HUMMING_USE_BATCH_INVARIANT 0
#define HUMMING_USE_M_MAJOR_INPUT_SCALE 0
#define HUMMING_GEMM_TYPE_ID 1
#define HUMMING_IS_INDEXED_GEMM 1
#define HUMMING_IS_GROUPED_GEMM 0
#define HUMMING_IS_GROUPED_CONTIGUOUS_GEMM 0
#define HUMMING_IS_GROUPED_MASKED_GEMM 0

#define HUMMING_USE_STREAM_K 1
#define HUMMING_WGMMA_USE_LATE_AS 0
#define HUMMING_WGMMA_SPLIT_ISSUE_WAIT 1
#define HUMMING_NUM_STAGES 3
#define HUMMING_PRODUCER_STAGE_UNROLL 3
#define HUMMING_CONSUMER_STAGE_UNROLL 3
#define HUMMING_NUM_CTAS_PER_SM 3
#define HUMMING_UMMA_NUM_DEQUANT_WARPGROUPS 1
#define HUMMING_UMMA_CTA_GROUP_SIZE 1
#define HUMMING_OUTPUT_CHUNK_ROWS 0
#define HUMMING_USE_WARP_SPEC 0
#define HUMMING_USE_TMA 0
#define HUMMING_USE_TMA_A 0
#define HUMMING_USE_TMA_AS 0
#define HUMMING_USE_TMA_AS2 0
#define HUMMING_USE_TMA_B 0
#define HUMMING_USE_TMA_C 0
#define HUMMING_USE_TMA_BS 0
#define HUMMING_USE_TMA_BS2 0
#define HUMMING_USE_TMA_BZP 0
#define HUMMING_USE_TMA_BIAS 0
#define HUMMING_MULTI_CAST_SIZE_A 1
#define HUMMING_MULTI_CAST_SIZE_B 1
#define HUMMING_USE_PDL 0
#define HUMMING_RASTER_GROUP_M 1
#define HUMMING_EVICT_WEIGHTS_FIRST 0
#define HUMMING_MMA_TYPE_ID 1
#define HUMMING_USE_UMMA_SS 0
#define HUMMING_NUM_THREADS 128
#define HUMMING_NUM_MATH_THREADS 128
#define HUMMING_NUM_LOAD_THREADS 128
#define HUMMING_SMEM_REUSE_MODE_ID 2
#define HUMMING_USE_UMMA_PIPELINE 0
#define HUMMING_USE_NATIVE_LDMATRIX_DEQUANT 0
#define HUMMING_BLOCK_SHAPE_M 16
#define HUMMING_BLOCK_SHAPE_N 128
#define HUMMING_BLOCK_SHAPE_K 128

#include <humming/kernel/humming.cuh>

namespace umminfer::dsv41::kernels {

namespace {

class HummingW13W4A8MmaOp {
 public:
  using ElementB = FloatingPointType<8, 4, 3>;
  static constexpr MmaType kMmaType = MmaType::WGMMA;
  using MmaShape = Shape<16, 64, 32>;

  using ValTypeC = float;
  using ValTypeD = float;

  static constexpr uint32_t kATypeBits = 8;
  static constexpr uint32_t kBTypeBits = 8;
  static constexpr uint32_t kCTypeBits = 32;
  static constexpr uint32_t kDTypeBits = 32;
  static constexpr bool kNativeMixed = false;

  using BRegisters = uint32_t[4];
  using CRegisters = float[8];
  using DRegisters = float[8];

  CUDA_INLINE
  static void fma(uint64_t& desc, uint32_t* b, float* d, bool pred = true) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
          "l"(desc), "r"(static_cast<uint32_t>(pred)));
  }

  CUDA_INLINE
  static void fma(uint64_t& desc, uint64_t& b_desc, float* d,
                  bool pred = true) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(b_desc), "l"(desc), "r"(static_cast<uint32_t>(pred)));
  }
};

class HummingW13W4A8LayerConfig {
 public:
  static constexpr auto kSmVersion = 90u;
  static constexpr auto kShapeN = 1152u;
  static constexpr auto kShapeK = 5120u;
  static constexpr auto kPadShapeN = 0u;
  static constexpr auto kPadShapeK = 0u;
  static constexpr auto kNumExperts = 384u;
  static constexpr auto kInputQuantMode = InputQuantizationMode::DynamicToken;
  static constexpr auto kInputScaleGroupSize = 0u;
  static constexpr auto kWeightScaleGroupSize = 32u;
  static constexpr auto kWeightScaleGroupSizeN = 0u;
  static constexpr auto kWeightScaleType = WeightScaleType::GROUP;
  static constexpr auto kWeightScale2Type = WeightScale2Type::TENSOR;
  static constexpr auto kUseIntWeightScale = false;
  static constexpr auto kUseFusedE8m0Scale = true;
  static constexpr auto kHasZeroPoint = false;
  static constexpr auto kIsFpZeroPoint = false;
  static constexpr auto kHasBias = false;
  static constexpr auto kUsePackedKLayout = false;
  static constexpr auto kIsChannelWeightScale = false;
  static constexpr auto kIsBlockWeightScale = false;
  static constexpr auto kIsGroupWeightScale = true;
  static constexpr auto kIsTensorWeightScale = false;
  static constexpr auto kIsChannelWeightScale2 = false;
  static constexpr auto kIsTensorWeightScale2 = true;
  static constexpr auto kHasChannelWeightScale = false;
  static constexpr auto kHasTensorWeightScale = true;
  static constexpr auto kHasInputScale = true;
  static constexpr auto kHasInputScale2 = false;
  static constexpr auto kIsGroupInputScale = false;
  static constexpr auto kIsTokenInputScale = true;
  static constexpr auto kIsTensorInputScale = false;
  static constexpr auto kIsTokenInputScale2 = false;
  static constexpr auto kIsTensorInputScale2 = false;
  static constexpr auto kUseRawWeight = false;
  static constexpr auto kUseFlatWeight = false;
  static constexpr auto kUseLdmatrixDequant = false;
  static constexpr auto kUseNativeDequant = false;
  static constexpr auto kUseBlockScaledMma = false;
  static constexpr auto kMmaScaleGroupSize = 32u;
};

class HummingW13W4A8ComputeConfig {
 public:
  static constexpr auto kUseF16Accum = false;
  static constexpr auto kUseBatchInvariant = false;
  static constexpr auto kUseMMajorInputScale = false;
  static constexpr auto kGemmType = GemmType::INDEXED;
  static constexpr auto kGemmTypeId = 1u;
  static constexpr auto kIsIndexedGemm = true;
  static constexpr auto kIsGroupedGemm = false;
  static constexpr auto kIsGroupedContiguousGemm = false;
  static constexpr auto kIsGroupedMaskedGemm = false;
};

class HummingW13W4A8TuningConfig {
 public:
  static constexpr auto kMmaType = MmaType::WGMMA;
  static constexpr auto kUseStreamK = true;
  static constexpr auto kWgmmaUseLateAS = false;
  static constexpr auto kWgmmaSplitIssueWait = true;
  static constexpr auto kNumStages = 3u;
  static constexpr auto kProducerStageUnroll = 3u;
  static constexpr auto kConsumerStageUnroll = 3u;
  static constexpr auto kNumCtasPerSm = 3u;
  static constexpr auto kUmmaNumDequantWarpgroups = 1u;
  static constexpr auto kUmmaCtaGroupSize = 1u;
  static constexpr auto kOutputChunkRows = 0u;
  static constexpr auto kUseWarpSpec = false;
  static constexpr auto kUseTma = false;
  static constexpr auto kUseTmaA = false;
  static constexpr auto kUseTmaAS = false;
  static constexpr auto kUseTmaAS2 = false;
  static constexpr auto kUseTmaB = false;
  static constexpr auto kUseTmaC = false;
  static constexpr auto kUseTmaBS = false;
  static constexpr auto kUseTmaBS2 = false;
  static constexpr auto kUseTmaBZP = false;
  static constexpr auto kUseTmaBias = false;
  static constexpr auto kSmemReuseMode = SmemReuseMode::ALL_STAGES;
  static constexpr auto kMultiCastSizeA = 1u;
  static constexpr auto kMultiCastSizeB = 1u;
  static constexpr auto kUsePdl = false;
  static constexpr auto kRasterGroupM = 1u;
  static constexpr auto kEvictWeightsFirst = false;
  static constexpr auto kMmaTypeId = 1u;
  static constexpr auto kUseUmmaSs = false;
  static constexpr auto kNumThreads = 128u;
  static constexpr auto kNumMathThreads = 128u;
  static constexpr auto kNumLoadThreads = 128u;
  static constexpr auto kSmemReuseModeId = 2u;
};

using W13W4A8SharedStorage = SharedStorage<
    HummingW13W4A8MmaOp,
    Shape<16, 128, 128>,
    Shape<16, 32, 128>,
    FloatingPointType<8, 4, 3>,
    FloatingPointType<4, 2, 1>,
    FloatingPointType<8, 8, 0>,
    HummingW13W4A8LayerConfig,
    HummingW13W4A8ComputeConfig,
    HummingW13W4A8TuningConfig>;

}  // namespace

void launch_dsv41_humming_moe_w13_tp4(
    const void* x_fp8, const float* x_scale, const void* w13_tc,
    const void* s13_tc, const float* ws2_13, void* gate_up_bf16,
    const uint32_t* sorted_ids, const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded, int32_t* locks, int m, int top_k,
    cudaStream_t stream) {
  constexpr size_t kSmemBytes = sizeof(W13W4A8SharedStorage);
  auto kernel_fn = humming<
      HummingW13W4A8MmaOp,
      Shape<0, 1152, 5120>,
      Shape<16, 128, 128>,
      Shape<16, 32, 128>,
      Shape<0, 0, 0>,
      FloatingPointType<8, 4, 3>,
      FloatingPointType<4, 2, 1>,
      FloatingPointType<16, 8, 7>,
      FloatingPointType<8, 8, 0>,
      HummingW13W4A8LayerConfig,
      HummingW13W4A8ComputeConfig,
      HummingW13W4A8TuningConfig>;

  static std::atomic<uint32_t> smem_inited{0};
  static int sm_counts[32] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit && !(smem_inited.load(std::memory_order_relaxed) & bit)) {
    int sms = 78;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    sm_counts[dev] = sms;
    cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemBytes));
    smem_inited.fetch_or(bit, std::memory_order_relaxed);
  }
  const int num_sms =
      (dev >= 0 && dev < 32 && sm_counts[dev] > 0) ? sm_counts[dev] : 78;
  const int grid_x = num_sms * 3;  // kNumCtasPerSm = 3

  kernel_fn<<<dim3(grid_x, 1, 1), dim3(128, 1, 1), kSmemBytes, stream>>>(
      const_cast<void*>(x_fp8),
      const_cast<void*>(w13_tc),
      gate_up_bf16,
      const_cast<float*>(x_scale),
      nullptr,
      const_cast<void*>(s13_tc),
      nullptr,
      nullptr,
      const_cast<float*>(ws2_13),
      sorted_ids,
      expert_ids,
      num_tokens_padded,
      nullptr,
      nullptr,
      locks,
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(top_k),
      false);
}

}  // namespace umminfer::dsv41::kernels
