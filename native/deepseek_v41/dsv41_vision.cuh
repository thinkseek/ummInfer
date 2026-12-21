// SPDX-License-Identifier: Apache-2.0
// Pure C++/CUDA 32-layer DeepSeek-V4.1 Vision ViT + 2-layer Aligner + image
// preprocessor (resize/pad/patchify matching inference/image_processor.py &
// inference/vision.py). Zero Python dependency.
#pragma once

#include "dsv41_config.hpp"
#include "dsv41_safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace umminfer::deepseek_v41 {

// Exact image-span token roles (matching inference/image_processor.py).
enum class ImageTokenType : int8_t {
  Text = -1,
  ImageStart = 0,
  Image = 1,
  ImageNewLine = 2,
  ImageEnd = 3,
};

struct VisionImagePlan {
  int orig_width = 0;
  int orig_height = 0;
  int best_width = 0;   // multiple of patch_size (14)
  int best_height = 0;  // multiple of patch_size (14)
  int n_vit_h = 0;      // best_height / 14
  int n_vit_w = 0;      // best_width / 14
  int n_llm_h = 0;      // ceil(n_vit_h / 3)
  int n_llm_w = 0;      // ceil(n_vit_w / 3)

  int num_vit_patches() const { return n_vit_h * n_vit_w; }
  int num_aligner_tokens() const { return n_llm_h * n_llm_w; }
  // Full LLM span: [IMAGE_START] + ([IMAGE]*n_llm_w + [IMAGE_NEW_LINE])*n_llm_h + [IMAGE_END]
  int num_span_tokens() const { return n_llm_h * (n_llm_w + 1) + 2; }
};

struct PreprocessedVisionImage {
  VisionImagePlan plan;
  // BF16 bits, shape [n_vit_h * n_vit_w, 3 * 14 * 14 = 588] in [c, py, px] order.
  std::vector<uint16_t> patches_bf16;
  // Length = plan.num_span_tokens().
  std::vector<ImageTokenType> token_types;
};

// Pure host resize planner matching inference/image_processor.py::plan_image_grid.
VisionImagePlan plan_vision_image_grid(int width, int height,
                                       const Dsv41VisionConfig& vc);

// Pure host token-type layout matching inference/image_processor.py::image_token_types.
std::vector<ImageTokenType> build_image_token_types(int n_llm_h, int n_llm_w);

// Pure host RGB uint8 HWC -> resized/padded (gray 127, bicubic) -> [-1,1] BF16 patches.
PreprocessedVisionImage preprocess_rgb_to_vision_patches(
    const uint8_t* rgb_hwc, int height, int width,
    const Dsv41VisionConfig& vc);

struct VisionEncodeOutput {
  VisionImagePlan plan;
  int hidden_size = 5120;
  // Non-owning device pointer to BF16 embeddings in encoder workspace:
  //   - encode_patches_to_device_bf16: [plan.num_aligner_tokens(), 5120]
  //   - encode_rgb_span_to_device_bf16: [plan.num_span_tokens(), 5120]
  //     (already includes image_start, image_newline, image_end delimiters!)
  const void* embeddings_bf16_dev = nullptr;
  int num_rows = 0;
  double vit_ms = 0.0;
};

// Pure C++/CUDA 32-layer ViT + 2-layer Aligner engine.
class Dsv41VisionEncoder {
 public:
  // Loads vision.*, aligner.*, and optional image_{start,newline,end} from model_dir.
  // When tp_world > 1 (2 or 4), shards ViT heads/MLP and Aligner across GPUs;
  // call link_tp_peers() after constructing all ranks before encoding.
  Dsv41VisionEncoder(const Dsv41Config& cfg, const std::string& model_dir,
                     int device_id = 0, int tp_rank = 0, int tp_world = 1);
  // Overload reusing an already-opened Dsv41Safetensors handle.
  Dsv41VisionEncoder(const Dsv41Config& cfg, const Dsv41Safetensors& weights,
                     int device_id = 0, int tp_rank = 0, int tp_world = 1);
  ~Dsv41VisionEncoder();

  Dsv41VisionEncoder(const Dsv41VisionEncoder&) = delete;
  Dsv41VisionEncoder& operator=(const Dsv41VisionEncoder&) = delete;

  // Wire zero-NCCL NVLink P2P AllReduce buffers & barriers across all TP ranks.
  static void link_tp_peers(const std::vector<Dsv41VisionEncoder*>& peers);

  int tp_rank() const;
  int tp_world() const;

  const Dsv41VisionConfig& vision_config() const;
  bool has_delimiter_embeddings() const;
  size_t weights_vram_bytes() const;
  size_t workspace_vram_bytes() const;

  // Run ViT + Aligner on pre-built host BF16 patches [n_vit_h * n_vit_w, 588].
  // Returns device BF16 pointer [n_llm_h * n_llm_w, 5120].
  VisionEncodeOutput encode_patches_to_device_bf16(
      const uint16_t* patches_bf16_host, int n_vit_h, int n_vit_w,
      void* cuda_stream = nullptr);

  // Run ViT + Aligner + delimiter span build on pre-built host BF16 patches
  // (avoids redundant CPU resize/patchify across TP ranks).
  VisionEncodeOutput encode_patches_span_to_device_bf16(
      const uint16_t* patches_bf16_host, const VisionImagePlan& plan,
      void* cuda_stream = nullptr);

  // End-to-end RGB uint8 HWC -> preprocess -> ViT + Aligner -> full image span
  // [n_llm_h * (n_llm_w + 1) + 2, 5120] BF16 on device (with start/newline/end).
  VisionEncodeOutput encode_rgb_span_to_device_bf16(
      const uint8_t* rgb_hwc_host, int height, int width,
      void* cuda_stream = nullptr);

  // Host FP32 helpers for standalone numerical parity tests against vision.py.
  std::vector<float> encode_patches_to_host_fp32(
      const uint16_t* patches_bf16_host, int n_vit_h, int n_vit_w,
      VisionImagePlan* out_plan = nullptr, double* out_ms = nullptr);

  std::vector<float> encode_rgb_to_host_fp32(
      const uint8_t* rgb_hwc_host, int height, int width,
      VisionImagePlan* out_plan = nullptr, double* out_ms = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace umminfer::deepseek_v41
