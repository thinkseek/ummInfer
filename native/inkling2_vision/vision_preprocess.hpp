// SPDX-License-Identifier: Apache-2.0
// Pure C++ host preprocessing, geometry, interpolation, RoPE math, and
// zero-dependency safetensors mmap reader for Inkling-2-Mini's vision encoder.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::inkling2_vision {

struct VisionConfig {
  int hidden_size = 1024;
  int intermediate_size = 4096;
  int num_hidden_layers = 23;
  int num_attention_heads = 16;
  int head_dim = 64;
  int num_channels = 3;
  int patch_size = 20;          // native_patch_size
  int spatial_merge_size = 2;   // adapter_merge_size
  int temporal_patch_size = 2;  // config metadata; images use grid_t=1
  int posemb_grid_size = 32;
  int projection_hidden_dim = 4096;
  bool projector_bias = false;
  int text_hidden_size = 2304;
  float layer_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
  int image_token_id = 200054;

  // Image processor defaults (processor_config.json)
  float rescale_factor = 0.00392156862745098f;  // 1.0 / 255.0
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
  float pad_value_raw = -1.0f;  // applied on 0..255 scale before rescale/norm

  int tile_size() const { return patch_size * spatial_merge_size; }  // 40
  int patch_dim() const {
    return num_channels * patch_size * patch_size;  // 1200
  }
  int merged_dim() const {
    return spatial_merge_size * spatial_merge_size * hidden_size;  // 4096
  }
};

// Loads vision_config (and optional image_token_id) from a model's config.json.
VisionConfig load_vision_config_from_json(const std::string& config_json_path);

struct ImageGridTHW {
  int t = 1;
  int h = 0;  // merged token rows = ceil(height / 40)
  int w = 0;  // merged token cols = ceil(width / 40)

  int num_merged_tokens() const { return t * h * w; }
  int patch_grid_h(int merge = 2) const { return h * merge; }
  int patch_grid_w(int merge = 2) const { return w * merge; }
  int num_native_patches(int merge = 2) const {
    return t * h * w * merge * merge;
  }
  int vit_seq_len(int merge = 2) const { return num_native_patches(merge) + 1; }
};

// Computes (1, ceil(H / tile), ceil(W / tile)) matching Inkling2ImageProcessor.
ImageGridTHW compute_image_grid_thw(int height, int width,
                                    const VisionConfig& cfg = VisionConfig{});

// Composites RGBA (H, W, 4) onto an 8x8 checkerboard (204 / 153) exactly
// matching Inkling2ImageProcessor.convert_to_rgb.
void rgba_to_rgb_checkerboard(const uint8_t* rgba_hwc, int height, int width,
                              std::vector<uint8_t>& out_rgb_hwc);

struct PreprocessedImage {
  ImageGridTHW grid_thw;
  // Exact HF Inkling2ImageProcessor output:
  // shape [num_merged_tokens, tile_size, tile_size, 3] float32.
  std::vector<float> pixel_values;
  // Exact Inkling2VisionEmbeddings patch input:
  // shape [num_native_patches, patch_size * patch_size * 3] float32,
  // ordered in spatial-merge-block order (br, bc, in_row, in_col).
  std::vector<float> flat_patches;
};

// Exact host preprocessing matching Inkling2ImageProcessor._preprocess and
// Inkling2VisionEmbeddings patch reshaping.
PreprocessedImage preprocess_rgb_to_patches(
    const uint8_t* rgb_hwc, int height, int width,
    const VisionConfig& cfg = VisionConfig{});

// Converts HF pixel_values [num_merged_tokens, 40, 40, 3] to flat_patches
// [num_native_patches, 1200] in spatial-merge-block order.
void pixel_values_to_flat_patches(const float* pixel_values,
                                  const ImageGridTHW& grid_thw,
                                  const VisionConfig& cfg,
                                  std::vector<float>& out_flat_patches);

struct PosembBilinearTaps {
  int num_patches = 0;
  // 4 flattened indices into [posemb_grid_size * posemb_grid_size] per patch.
  std::vector<int32_t> indices;  // [num_patches * 4]
  // 4 bilinear weights per patch (sum to 1.0).
  std::vector<float> weights;    // [num_patches * 4]
};

// Exact match to get_vision_interpolation_indices_and_weights(
//   mode="bilinear", align_corners=False, padding="border", spatial_merge_size)
PosembBilinearTaps compute_posemb_bilinear_taps(
    const ImageGridTHW& grid_thw, const VisionConfig& cfg = VisionConfig{});

struct AxialRopeTable {
  int seq_len = 0;
  int num_pairs = 32;  // head_dim / 2
  // For each token s in [0, seq_len), pair j in [0, 32):
  //   j in [0, 16)  -> pos_w * inv_freq[j]
  //   j in [16, 32) -> pos_h * inv_freq[j - 16]
  // Token 0 is CLS at (0, 0); patch p = s - 1 is at 1-indexed (row+1, col+1).
  std::vector<float> cos_table;  // [seq_len * num_pairs]
  std::vector<float> sin_table;  // [seq_len * num_pairs]
};

AxialRopeTable compute_axial_rope_cos_sin(
    const ImageGridTHW& grid_thw, const VisionConfig& cfg = VisionConfig{});

// Self-contained mmap-backed safetensors reader (zero external dependencies).
struct SafetensorInfo {
  std::string dtype;
  std::vector<size_t> shape;
  size_t byte_offset = 0;
  size_t byte_size = 0;
};

class SafetensorsReader {
 public:
  explicit SafetensorsReader(const std::string& path);
  ~SafetensorsReader();
  SafetensorsReader(const SafetensorsReader&) = delete;
  SafetensorsReader& operator=(const SafetensorsReader&) = delete;

  bool contains(const std::string& name) const {
    return tensors_.count(name) != 0;
  }
  const SafetensorInfo& info(const std::string& name) const;
  const void* data_ptr(const SafetensorInfo& t) const;
  const std::unordered_map<std::string, SafetensorInfo>& tensors() const {
    return tensors_;
  }
  static size_t dtype_bytes(const std::string& dtype);

 private:
  int fd_ = -1;
  void* mapping_ = nullptr;
  size_t mapping_size_ = 0;
  size_t data_region_ = 0;
  std::unordered_map<std::string, SafetensorInfo> tensors_;
};

}  // namespace umminfer::inkling2_vision
