// SPDX-License-Identifier: Apache-2.0
// M1 weight-store facade: mmaps the main NVFP4/MXFP8/BF16 shard and the
// separate BF16 MTP shard and exposes typed, zero-copy access plus host
// dequantization of expert slices. Full GPU residency and the engine-side
// tensor catalog arrive in M2; this class only proves layout understanding.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "bf16.hpp"
#include "inkling2_safetensors.hpp"

namespace umminfer::inkling2 {

class ModelStore {
 public:
  explicit ModelStore(const std::string& model_dir);

  const SafetensorsFile& main() const { return *main_; }
  const SafetensorsFile& mtp() const { return *mtp_; }

  bool has_main(const std::string& name) const { return main_->contains(name); }
  bool has_mtp(const std::string& name) const { return mtp_->contains(name); }

  // Typed views into mmap storage. Throws on dtype/name mismatch.
  const Bf16* bf16_main(const std::string& name) const;
  const float* f32_main(const std::string& name) const;
  const uint8_t* bytes_main(const std::string& name) const;
  const Bf16* bf16_mtp(const std::string& name) const;

  // Dequantize one expert/row slice of an expert tensor for host parity
  // checks. layer selects the physical layer (NVFP4 0..19, MXFP8 20..23);
  // kind is "w13" or "w2"; expert and row select one output row.
  // Returns cols values in float (2304 for w13, 1152 for w2).
  std::vector<float> dequant_expert_row(int layer, const std::string& kind,
                                        int expert, int row) const;

 private:
  std::unique_ptr<SafetensorsFile> main_;
  std::unique_ptr<SafetensorsFile> mtp_;
};

}  // namespace umminfer::inkling2
