// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA native vision encoder for Inkling-2-Mini (Hopper SM90).
#pragma once

#include "vision_preprocess.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace umminfer::inkling2_vision {

struct VisionEncodeResult {
  ImageGridTHW grid_thw;
  int num_tokens = 0;       // grid_thw.num_merged_tokens()
  int hidden_size = 2304;   // text_hidden_size
  // Non-owning device pointer to BF16 [num_tokens, hidden_size] embeddings in
  // encoder workspace (valid until next encode call or encoder destruction).
  const void* embeddings_bf16_dev = nullptr;
};

class Inkling2VisionEncoder {
 public:
  // Loads vision_config from <model_dir>/config.json and all 422 model.visual.*
  // BF16 weights via mmap from <model_dir>/model-00001-of-00001.safetensors.
  // If use_fp8 is true (or env UMM_INKLING2_VISION_FP8=1), ViT + projector
  // linear GEMMs run in Hopper FP8 E4M3 with dynamic per-tensor activation
  // scaling.
  explicit Inkling2VisionEncoder(const std::string& model_dir,
                                 bool use_fp8 = false);
  ~Inkling2VisionEncoder();

  Inkling2VisionEncoder(const Inkling2VisionEncoder&) = delete;
  Inkling2VisionEncoder& operator=(const Inkling2VisionEncoder&) = delete;

  const VisionConfig& config() const;
  bool fp8_enabled() const;
  bool cuda_graph_enabled() const;
  size_t weights_vram_bytes() const;
  size_t workspace_vram_bytes() const;

  // Encode raw RGB uint8 (H, W, 3) on host -> device BF16 [num_tokens, 2304].
  // Zero per-request cudaMalloc (reuses grow-only workspace).
  // Pass cudaStream_t cast to void* (or nullptr for internal stream).
  VisionEncodeResult encode_rgb_to_device_bf16(const uint8_t* rgb_hwc_host,
                                               int height, int width,
                                               void* cuda_stream = nullptr);

  // Encode raw RGB uint8 (H, W, 3) and copy BF16 embeddings into a
  // caller-owned device buffer (ready to scatter into LLM kImageTokenId slots).
  void encode_rgb_into_device_bf16(const uint8_t* rgb_hwc_host, int height,
                                   int width, void* dst_bf16_dev,
                                   size_t dst_capacity_elems,
                                   ImageGridTHW* out_grid = nullptr,
                                   void* cuda_stream = nullptr);

  // Convenience host FP32 output for testing / verification.
  std::vector<float> encode_rgb_to_host_fp32(const uint8_t* rgb_hwc_host,
                                             int height, int width,
                                             ImageGridTHW* out_grid = nullptr);

  // Encode pre-normalized HF pixel_values [num_tokens, 40, 40, 3] FP32 on host.
  std::vector<float> encode_pixel_values_to_host_fp32(
      const float* pixel_values_host, int grid_h, int grid_w);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::inkling2_vision
