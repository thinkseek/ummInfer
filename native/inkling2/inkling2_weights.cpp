// SPDX-License-Identifier: Apache-2.0
#include "inkling2_weights.hpp"

#include <stdexcept>

#include "inkling_quant.hpp"

namespace umminfer::inkling2 {

ModelStore::ModelStore(const std::string& model_dir) {
  main_ = std::make_unique<SafetensorsFile>(
      model_dir + "/model-00001-of-00001.safetensors");
  mtp_ = std::make_unique<SafetensorsFile>(model_dir + "/mtp.safetensors");
}

const Bf16* ModelStore::bf16_main(const std::string& name) const {
  const auto& t = main_->info(name);
  if (t.dtype != "BF16") throw std::invalid_argument("not BF16: " + name);
  return static_cast<const Bf16*>(main_->host_ptr(t));
}

const float* ModelStore::f32_main(const std::string& name) const {
  const auto& t = main_->info(name);
  if (t.dtype != "F32") throw std::invalid_argument("not F32: " + name);
  return static_cast<const float*>(main_->host_ptr(t));
}

const uint8_t* ModelStore::bytes_main(const std::string& name) const {
  const auto& t = main_->info(name);
  return static_cast<const uint8_t*>(main_->host_ptr(t));
}

const Bf16* ModelStore::bf16_mtp(const std::string& name) const {
  const auto& t = mtp_->info(name);
  if (t.dtype != "BF16") throw std::invalid_argument("not BF16: " + name);
  return static_cast<const Bf16*>(mtp_->host_ptr(t));
}

std::vector<float> ModelStore::dequant_expert_row(int layer,
                                                  const std::string& kind,
                                                  int expert, int row) const {
  if (kind != "w13" && kind != "w2")
    throw std::invalid_argument("kind must be w13 or w2");
  const std::string prefix = "model.llm.layers." + std::to_string(layer) +
                             ".mlp.experts." + kind + "_weight";
  const auto& w = main_->info(prefix);
  const int experts = static_cast<int>(w.shape[0]);
  const int rows = static_cast<int>(w.shape[1]);
  if (expert < 0 || expert >= experts || row < 0 || row >= rows)
    throw std::invalid_argument("expert/row out of range");
  const size_t plane = static_cast<size_t>(rows) * w.shape[2];
  const size_t row_bytes = w.shape[2];
  const uint8_t* wp =
      static_cast<const uint8_t*>(main_->host_ptr(w)) +
      (static_cast<size_t>(expert) * plane +
       static_cast<size_t>(row) * row_bytes);

  if (layer <= 19) {  // NVFP4
    const auto& st = main_->info(prefix + "_scale");
    const auto& at = main_->info(prefix + "_amax");
    const auto& dt = main_->info(prefix + "_outer_scale_denominator");
    const uint8_t* sp =
        static_cast<const uint8_t*>(main_->host_ptr(st)) +
        (static_cast<size_t>(expert) * rows + row) * st.shape[2];
    const float amax =
        static_cast<const float*>(main_->host_ptr(at))[expert];
    const float denom = *static_cast<const float*>(main_->host_ptr(dt));
    const float outer = amax / denom;
    const int packed_cols = static_cast<int>(w.shape[2]);
    const int cols = packed_cols * 2;
    std::vector<float> out(cols);
    for (int b = 0; b < packed_cols / 8; ++b) {
      dequant_nvfp4_block16(wp + b * 8, sp[b], outer, out.data() + b * 16);
    }
    // The reference op stores BF16 at the end of dequantization; round here so
    // host parity compares against the same representable values.
    for (float& v : out) v = Bf16(v).to_float();
    return out;
  }
  // MXFP8 (layers 20..23)
  const auto& st = main_->info(prefix + "_scale");
  const uint8_t* sp =
      static_cast<const uint8_t*>(main_->host_ptr(st)) +
      (static_cast<size_t>(expert) * rows + row) * st.shape[2];
  const int cols = static_cast<int>(w.shape[2]);
  std::vector<float> out(cols);
  for (int b = 0; b < cols / 32; ++b) {
    dequant_mxfp8_block32(wp + b * 32, sp[b], out.data() + b * 32);
  }
  for (float& v : out) v = Bf16(v).to_float();
  return out;
}

}  // namespace umminfer::inkling2
