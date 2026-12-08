// SPDX-License-Identifier: Apache-2.0
// Text encoder parity: runs the native Qwen3VL text tower over the golden
// token ids and compares hidden_states[50] against the PyTorch reference npy
// via cosine similarity and max abs error. Requires H3_MODEL_DIR and
// H3_GOLDEN_DIR in the environment (set only on a CUDA host).
#include "h3/npy.hpp"
#include "h3/text_encoder.hpp"
#include "h3/weights.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using namespace umminfer::h3;

int main() {
  const char* model = std::getenv("H3_MODEL_DIR");
  const char* golden = std::getenv("H3_GOLDEN_DIR");
  if (!model || !golden) {
    std::printf("h3_text_parity: skipped\n");
    return 0;
  }
  const NpyArray ids_npy =
      read_npy(std::string(golden) + "/token_ids.npy");
  const NpyArray ref_npy =
      read_npy(std::string(golden) + "/text_hidden50.npy");
  if (ids_npy.descr != "<i8" || ref_npy.descr != "<f4")
    throw std::runtime_error("unexpected golden dtypes");
  std::vector<int> ids(ids_npy.numel());
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>(ids_npy.i64()[i]);
  const int n = static_cast<int>(ids.size());
  if (ref_npy.shape.size() != 3 || ref_npy.shape[1] != n)
    throw std::runtime_error("golden hidden shape mismatch");

  H3Runtime rt(0);
  WeightStore ws(rt, std::string(model) + "/text_encoder");
  auto te = load_text_encoder(ws);
  DeviceBuf got({n, kTeHidden}, DType::kBF16);
  text_encode(rt, *te, ids, got.bf16());

  std::vector<uint16_t> host(n * kTeHidden);
  cudaMemcpy(host.data(), got.data, host.size() * 2, cudaMemcpyDeviceToHost);
  const float* ref = ref_npy.f32();
  double dot = 0, na = 0, nb = 0, max_abs = 0;
  for (size_t i = 0; i < host.size(); ++i) {
    float a = bits_to_bf16_float(host[i]);
    float b = ref[i];
    dot += (double)a * b;
    na += (double)a * a;
    nb += (double)b * b;
    max_abs = std::max(max_abs, (double)std::fabs(a - b));
  }
  const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
  std::printf("text hidden[50] cosine=%.6f max_abs=%.5f n=%d\n", cos, max_abs,
              n);
  if (cos < 0.999) {
    std::fprintf(stderr, "text parity below threshold\n");
    return 1;
  }
  std::printf("h3_text_parity: ok\n");
  return 0;
}
