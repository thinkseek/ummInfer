// SPDX-License-Identifier: Apache-2.0
// End-to-end MiniMax-H3-Image engine. Supports dual-GPU (text tower on one
// GPU, DiT+VAE on another) or single-GPU (text tower unloaded before DiT+VAE),
// in BF16 reference or Hopper SM90 FP8 E4M3 precision (UMM_H3_FP8=1 / --prec fp8).
#pragma once

#if defined(__has_include)
#if __has_include("umminfer/native/hot_reload_abi.hpp")
#include "umminfer/native/hot_reload_abi.hpp"
#else
#include "../../include/umminfer/native/hot_reload_abi.hpp"
#endif
#else
#include "umminfer/native/hot_reload_abi.hpp"
#endif

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// The CUDA method bodies are inline below and visible only to nvcc TUs. Plain
// host compilers that include this header (hot-reload verify, stage CLI) see
// the declaration-only pimpl; they never instantiate SharedH3TextEncoder.
#ifdef __CUDACC__
#include "text_encoder.hpp"
#endif

namespace umminfer::h3 {

// Strict comma-separated non-negative decimal GPU list ("0,1,2,3"). Rejects
// whitespace, signs, empty tokens and trailing commas. Host-only and CUDA-free
// so stage flag tests exercise the exact parser the binaries use.
inline bool parse_dit_gpus_csv(const std::string& text,
                                std::vector<int>* out) {
  out->clear();
  if (text.empty()) return false;
  size_t begin = 0;
  while (begin <= text.size()) {
    const size_t comma = text.find(',', begin);
    const std::string token =
        text.substr(begin, comma == std::string::npos
                               ? std::string::npos
                               : comma - begin);
    if (token.empty() ||
        token.find_first_not_of("0123456789") != std::string::npos) {
      return false;
    }
    int value = 0;
    try {
      size_t used = 0;
      value = std::stoi(token, &used, 10);
      if (used != token.size() || value < 0) return false;
    } catch (...) {
      return false;
    }
    out->push_back(value);
    if (comma == std::string::npos) break;
    begin = comma + 1;
  }
  return !out->empty();
}

// CLI-level fail-closed shape gate: world size in {1,2,4} and unique ids.
// In-range and peer-access topology is validated by the engine at load.
inline bool validate_dit_gpus_shape(const std::vector<int>& gpus,
                                     std::string* err) {
  if (gpus.empty()) {
    if (err) *err = "empty GPU list";
    return false;
  }
  if (gpus.size() != 1 && gpus.size() != 2 && gpus.size() != 4) {
    if (err) *err = "GPU list size must be 1, 2, or 4";
    return false;
  }
  for (size_t i = 0; i < gpus.size(); ++i) {
    for (size_t j = i + 1; j < gpus.size(); ++j) {
      if (gpus[i] == gpus[j]) {
        if (err) *err = "duplicate GPU id " + std::to_string(gpus[i]);
        return false;
      }
    }
  }
  return true;
}

// Throwing flag-parser helper used by the stage CLIs.
inline std::vector<int> parse_dit_gpus_flag(const std::string& text,
                                             const char* option) {
  std::vector<int> gpus;
  std::string err;
  if (!parse_dit_gpus_csv(text, &gpus)) {
    throw std::runtime_error(std::string("invalid ") + option + ": " + text);
  }
  if (!validate_dit_gpus_shape(gpus, &err)) {
    throw std::runtime_error(std::string("invalid ") + option + ": " + err);
  }
  return gpus;
}

// Thread-safe shared resident Qwen3VL-32B text tower. H3ResidentEngine and
// H3VideoResidentEngine accept the same instance so co-deployed image and video
// pipelines load the language-model weights once instead of twice. Every
// encode call is serialized by an internal mutex; the returned BF16 hidden
// states are copied to the host and are bit-identical to the private path.
class SharedH3TextEncoder {
 public:
  SharedH3TextEncoder(const std::string& model_dir, int text_gpu, bool fp8);
  ~SharedH3TextEncoder();
  SharedH3TextEncoder(const SharedH3TextEncoder&) = delete;
  SharedH3TextEncoder& operator=(const SharedH3TextEncoder&) = delete;

  int device() const;

  // Runs layers 0..49 and returns Nt*kTeHidden BF16 values as host uint16.
  std::vector<uint16_t> encode_bf16_host(const std::vector<int>& token_ids,
                                        long* encode_ms = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::shared_ptr<SharedH3TextEncoder> create_shared_h3_text_encoder(
    const std::string& model_dir, int text_gpu, bool fp8);

// P3b L3 native CUDA kernel hot-reload result (matches inkling2 ABI).
struct H3KernelReloadResult {
  bool committed = false;
  uint64_t logic_generation = 1;
  uint64_t incarnation = 1;
  double drain_ms = 0.0;
  double load_ms = 0.0;
  double total_ms = 0.0;
  std::string sha256;
  std::string error;
  umminfer::native_hot_reload::CudaGraphGuardStats guard_stats;
};

struct H3Params {
  std::string model_dir;
  std::string prompt;
  std::string out_path;
  std::string init_latent_npy;  // optional F32 [24, lh, lw] npy for parity
  int width = 1024;
  int height = 1024;
  uint64_t seed = 42;
  bool fp8 = false;
  int gpu = 0;            // DiT + VAE device
  int text_gpu = 0;       // text encoder device (same as gpu = single-GPU)
  int dit_gpu2 = -1;      // optional 2nd DiT GPU for NVLink TP=2 (-1 = off)
  // Explicit generalized TP=N DiT GPU list (size 1/2/4), rank 0 on `gpu`.
  // Non-empty wins over dit_gpu2.
  std::vector<int> dit_gpus;
  int warmup_runs = 0;    // optional warm runs before timed measurement
  // Edit/reference-image conditioning. ref_images holds decoded-container
  // bytes (PNG/JPEG); ref_image_bytes is the single-image convenience field.
  std::string ref_image_bytes;
  std::vector<std::string> ref_images;
};

struct H3Timings {
  long load_ms = 0;
  long encode_ms = 0;
  long denoise_ms = 0;
  long vae_ms = 0;
  long total_ms = 0;
  int dit_evals = 0;  // actual DiT forward evaluations (TeaCache/skip aware)
  size_t peak_bytes = 0;
};

int run_h3(const H3Params& p, H3Timings* t);
int run_h3_png(const H3Params& p, std::string* png_out, H3Timings* t);

// Resident MiniMax-H3-Image engine for production serving (loads tokenizer,
// DiT, VAE, and—when text_gpu != gpu—Qwen3VL text tower once at startup so
// warm 1024x1024 6-step requests run in ~1.6 s with zero weight reloads).
class H3ResidentEngine {
 public:
  H3ResidentEngine(const std::string& model_dir, int gpu, int text_gpu,
                   bool fp8, int dit_gpu2 = -1,
                   std::shared_ptr<SharedH3TextEncoder> shared_text = nullptr,
                   const std::vector<int>& dit_gpus = {});
  ~H3ResidentEngine();
  H3ResidentEngine(const H3ResidentEngine&) = delete;
  H3ResidentEngine& operator=(const H3ResidentEngine&) = delete;

  std::string generate_png(const std::string& prompt, int width, int height,
                           uint64_t seed, H3Timings* t = nullptr);

  // Reference-image edit (`edit`/I2I). ref_bytes are encoded PNG/JPEG bytes
  // (one or more references; the first is used for the NS-06 slot edit).
  // Fail-closed on corrupt or unsupported image bytes.
  // eval_steps optionally selects which of the 6 PDD steps run a full DiT
  // forward; omitted steps reuse the last velocity (TeaCache-family step
  // reuse). nullptr selects the calibrated fast edit schedule {0,2,5}; pass
  // {0..5} for the exact six-evaluation reference trajectory.
  std::string generate_edit_png(const std::string& prompt,
                                const std::vector<std::string>& ref_bytes,
                                int width, int height, uint64_t seed,
                                H3Timings* t = nullptr,
                                const std::vector<int>* eval_steps = nullptr);

  // P3b .cubin live hot-reload (ZERO weight reload):
  // Drain active GPU stream(s), verify SHA-256 and all required extern "C"
  // symbols fail-closed via CUDA Driver API (cuModuleLoadData), invalidate
  // captured DiT CUDA Graphs (1-GPU & TP=2) so next generate_png transparently
  // recaptures with the new CUfunctions, advance logic_generation via 2PC,
  // and unload retired CUmodule(s).
  H3KernelReloadResult reload_kernels_cubin(
      const std::string& cubin_path, const std::string& expected_sha256 = "");

  // Revert hot DiT dispatch back to statically linked built-in CUDA kernels.
  H3KernelReloadResult rollback_kernels_cubin();

  // Structured JSON status of P3b hot-reload state, CudaGraphGuard counters,
  // and weight residency.
  std::string hot_reload_status_json() const;

  umminfer::native_hot_reload::CudaGraphGuardStats graph_guard_stats() const;
  uint64_t bump_logic_generation();
  uint64_t bump_layout_epoch();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#ifdef __CUDACC__
// Inline so every CUDA target that consumes the shared handle (including the
// standalone h3_video target and the h3-video stage binary, which do not
// compile engine.cu) gets the definitions without linking the image-only
// DiT/VAE closure. Only the text-encoder subset is referenced here.
struct SharedH3TextEncoder::Impl {
  int text_gpu = 0;
  std::unique_ptr<H3Runtime> rt;
  std::unique_ptr<WeightStore> ws;
  std::unique_ptr<H3TextEncoder> te;
  std::mutex encode_mu;
};

inline SharedH3TextEncoder::SharedH3TextEncoder(const std::string& model_dir,
                                                 int text_gpu, bool fp8)
    : impl_(std::make_unique<Impl>()) {
  // The Qwen3VL text tower currently runs BF16 only; fp8 is retained in the
  // signature for ABI/source compatibility and selects no path yet.
  (void)fp8;
  impl_->text_gpu = text_gpu;
  impl_->rt = std::make_unique<H3Runtime>(text_gpu);
  impl_->ws =
      std::make_unique<WeightStore>(*impl_->rt, model_dir + "/text_encoder");
  impl_->te = load_text_encoder(*impl_->ws);
  impl_->rt->sync();
}

inline SharedH3TextEncoder::~SharedH3TextEncoder() = default;

inline int SharedH3TextEncoder::device() const { return impl_->text_gpu; }

inline std::vector<uint16_t> SharedH3TextEncoder::encode_bf16_host(
    const std::vector<int>& token_ids, long* encode_ms) {
  std::lock_guard<std::mutex> lock(impl_->encode_mu);
  const auto t0 = std::chrono::steady_clock::now();
  const int nt = static_cast<int>(token_ids.size());
  H3_CUDA_CHECK(cudaSetDevice(impl_->text_gpu));
  DeviceBuf hidden({nt, kTeHidden}, DType::kBF16);
  text_encode(*impl_->rt, *impl_->te, token_ids, hidden.bf16());
  impl_->rt->sync();
  std::vector<uint16_t> host(static_cast<size_t>(nt) * kTeHidden);
  H3_CUDA_CHECK(cudaMemcpy(host.data(), hidden.data,
                          host.size() * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost));
  if (encode_ms) {
    *encode_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
  }
  return host;
}

inline std::shared_ptr<SharedH3TextEncoder> create_shared_h3_text_encoder(
    const std::string& model_dir, int text_gpu, bool fp8) {
  return std::make_shared<SharedH3TextEncoder>(model_dir, text_gpu, fp8);
}
#endif  // __CUDACC__

}  // namespace umminfer::h3
