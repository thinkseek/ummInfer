// SPDX-License-Identifier: Apache-2.0
// Strongly-typed configuration for DeepSeek-V4.1-Flash (1017 / 1214).
// Parsed directly from HuggingFace config.json with zero Python dependency.
#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace umminfer::deepseek_v41 {

struct Dsv41QuantizationConfig {
  std::string quant_method = "fp8";
  std::string activation_scheme = "dynamic";
  std::array<int, 2> weight_block_size = {32, 32};
  std::string scale_fmt = "ue8m0";
  std::string expert_dtype = "fp4";

  bool is_ue8m0() const { return scale_fmt == "ue8m0"; }
  bool is_mxfp4_experts() const { return expert_dtype == "fp4"; }
  int block_m() const { return weight_block_size[0]; }
  int block_k() const { return weight_block_size[1]; }
};

struct Dsv41RopeScalingConfig {
  std::string rope_type = "yarn";
  double factor = 16.0;
  double beta_fast = 32.0;
  double beta_slow = 1.0;
  int original_max_position_embeddings = 65536;
};

struct Dsv41TextConfig {
  std::string model_type = "deepseek_v41_text";
  int vocab_size = 129280;
  int hidden_size = 5120;
  int moe_intermediate_size = 2304;
  int num_hidden_layers = 40;
  int num_attention_heads = 64;
  int num_key_value_heads = 1;
  int head_dim = 512;
  int qk_rope_head_dim = 64;
  int q_lora_rank = 1280;
  int o_lora_rank = 1024;
  int o_groups = 8;
  std::string hidden_act = "silu";
  float swiglu_limit = 10.0f;
  double rms_norm_eps = 1e-20;
  bool attention_bias = false;
  float attention_dropout = 0.0f;
  float initializer_range = 0.02f;
  bool use_cache = true;
  bool tie_word_embeddings = false;
  int max_position_embeddings = 1048576;
  double rope_theta = 10000.0;
  Dsv41RopeScalingConfig rope_scaling;

  // MoE
  int n_routed_experts = 384;
  int n_shared_experts = 1;
  int num_experts_per_tok = 6;
  std::string scoring_func = "sqrtsoftplus";
  std::string topk_method = "noaux_tc";
  bool norm_topk_prob = true;
  float routed_scaling_factor = 1.5f;

  // Sparse MLA / CSA2 + Compressed KV + Indexer
  int sliding_window = 128;
  // Length = num_hidden_layers + num_nextn_predict_layers (43 for V4.1-Flash).
  std::vector<int> compress_ratios;
  double compress_rope_theta = 160000.0;
  std::vector<int> kv_source_layer_ids;
  std::vector<int> index_source_layer_ids;
  int index_n_heads = 32;
  int index_head_dim = 128;
  int index_topk = 512;
  int candidate_source_layer_id = 20;
  int candidate_topk_blocks = 2048;
  int candidate_block_size = 8;

  // 4-Stream Hyper-Connections (mHC)
  int hc_mult = 4;
  int hc_sinkhorn_iters = 20;
  float hc_eps = 1e-6f;

  // Engram conditional memory (resident in host RAM)
  std::vector<int> engram_layer_ids;
  std::vector<int64_t> engram_num_embeddings;
  int engram_max_ngram_size = 4;
  int64_t engram_vocab_size = 16000000;
  int engram_n_heads = 8;
  int engram_head_dim = 256;
  int engram_pad_token_id = 2;
  int engram_compressed_vocab_size = 99092;

  // DSpark / MTP speculative drafter
  int num_nextn_predict_layers = 3;
  int dspark_block_size = 5;
  int dspark_noise_token_id = 128799;
  std::vector<int> dspark_target_layer_ids;
  int dspark_markov_rank = 256;
  int dspark_n_routed_experts = 128;
  int dspark_num_experts_per_tok = 3;

  // Derived geometry helpers
  int qk_nope_head_dim() const { return head_dim - qk_rope_head_dim; }
  int total_q_dim() const { return num_attention_heads * head_dim; }
  int wo_a_out_dim() const { return o_groups * o_lora_rank; }
  int wo_a_in_dim() const { return (num_attention_heads / o_groups) * head_dim; }
  int hc_dim() const { return hc_mult * hidden_size; }
  int hc_mix_dim() const { return (2 + hc_mult) * hc_mult; }  // 24 for hc_mult=4
  int engram_n_hash_cols() const {
    return (engram_max_ngram_size - 1) * engram_n_heads;  // 24
  }
  int engram_wkv_in_dim() const {
    return engram_n_hash_cols() * engram_head_dim;  // 6144
  }
  int engram_wkv_out_dim() const {
    return hidden_size * (hc_mult + 1);  // 25600
  }
  int total_layers_with_mtp() const {
    return num_hidden_layers + num_nextn_predict_layers;
  }

  int compress_ratio(int layer_id) const {
    if (layer_id < 0 || static_cast<size_t>(layer_id) >= compress_ratios.size()) {
      return 0;
    }
    return compress_ratios[static_cast<size_t>(layer_id)];
  }

  bool is_kv_source_layer(int layer_id) const {
    return std::find(kv_source_layer_ids.begin(), kv_source_layer_ids.end(),
                     layer_id) != kv_source_layer_ids.end();
  }

  bool is_index_source_layer(int layer_id) const {
    return std::find(index_source_layer_ids.begin(),
                     index_source_layer_ids.end(),
                     layer_id) != index_source_layer_ids.end();
  }

  // Returns the most recent kv_source layer <= layer_id when compress_ratio > 0,
  // or -1 if this layer is sliding-window-only (compress_ratio == 0).
  int kv_source_for_layer(int layer_id) const {
    if (compress_ratio(layer_id) <= 0) return -1;
    int src = -1;
    for (int id : kv_source_layer_ids) {
      if (id <= layer_id) src = id;
    }
    return src;
  }

  // Returns the most recent index_source layer <= layer_id when compress_ratio > 0,
  // or -1 if this layer has no sparse compressed attention.
  int index_source_for_layer(int layer_id) const {
    if (compress_ratio(layer_id) <= 0) return -1;
    int src = -1;
    for (int id : index_source_layer_ids) {
      if (id <= layer_id) src = id;
    }
    return src;
  }

  // True iff the checkpoint contains layers.{l}.attn.compressor.* weights.
  bool has_compressor(int layer_id) const { return is_kv_source_layer(layer_id); }

  // True iff compressor.wgate.weight exists (only when compress_ratio > 1).
  bool has_compressor_wgate(int layer_id) const {
    return is_kv_source_layer(layer_id) && compress_ratio(layer_id) > 1;
  }

  // True iff layers.{l}.attn.indexer.wq_b / weights_proj exist.
  bool has_indexer_q(int layer_id) const {
    return is_index_source_layer(layer_id);
  }

  // True iff layers.{l}.attn.indexer.wk / k_norm exist (produced at kv_source).
  bool has_indexer_k(int layer_id) const { return is_kv_source_layer(layer_id); }

  bool is_engram_layer(int layer_id) const {
    return engram_layer_index(layer_id) >= 0;
  }

  int engram_layer_index(int layer_id) const {
    for (size_t i = 0; i < engram_layer_ids.size(); ++i) {
      if (engram_layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
  }
};

struct Dsv41VisionConfig {
  std::string model_type = "deepseek_v41_vision";
  int num_hidden_layers = 32;
  int hidden_size = 1024;
  int num_attention_heads = 16;
  int intermediate_size = 2816;
  int patch_size = 14;
  float rope_theta = 10000.0f;
  int downsample_ratio = 3;
  int max_image_tokens = 1024;
  int min_pixels = 295936;
  std::optional<double> max_wh_ratio;

  bool enabled() const { return num_hidden_layers > 0; }
  int head_dim() const { return hidden_size / num_attention_heads; }  // 64
  int rope_dim() const { return head_dim() / 2; }                     // 32
  int patch_in_dim() const { return 3 * patch_size * patch_size; }    // 588
  int aligner_in_dim() const {
    return hidden_size * downsample_ratio * downsample_ratio;  // 9216
  }
};

struct Dsv41Config {
  std::vector<std::string> architectures;
  std::string model_type = "deepseek_v41";
  std::string dtype = "bfloat16";
  std::string transformers_version;
  int bos_token_id = 0;
  int eos_token_id = 1;
  int pad_token_id = 2;
  int image_token_id = 129264;

  Dsv41QuantizationConfig quantization_config;
  Dsv41TextConfig text_config;
  Dsv41VisionConfig vision_config;

  static Dsv41Config from_json(const nlohmann::json& j) {
    Dsv41Config cfg;
    if (j.contains("architectures") && j["architectures"].is_array()) {
      cfg.architectures = j["architectures"].get<std::vector<std::string>>();
    }
    cfg.model_type = j.value("model_type", cfg.model_type);
    cfg.dtype = j.value("dtype", cfg.dtype);
    cfg.transformers_version = j.value("transformers_version", std::string{});
    cfg.bos_token_id = j.value("bos_token_id", cfg.bos_token_id);
    cfg.eos_token_id = j.value("eos_token_id", cfg.eos_token_id);
    cfg.pad_token_id = j.value("pad_token_id", cfg.pad_token_id);
    cfg.image_token_id = j.value("image_token_id", cfg.image_token_id);

    if (j.contains("quantization_config") && j["quantization_config"].is_object()) {
      const auto& q = j["quantization_config"];
      auto& qc = cfg.quantization_config;
      qc.quant_method = q.value("quant_method", qc.quant_method);
      qc.activation_scheme = q.value("activation_scheme", qc.activation_scheme);
      if (q.contains("weight_block_size") && q["weight_block_size"].is_array() &&
          q["weight_block_size"].size() == 2) {
        qc.weight_block_size[0] = q["weight_block_size"][0].get<int>();
        qc.weight_block_size[1] = q["weight_block_size"][1].get<int>();
      }
      qc.scale_fmt = q.value("scale_fmt", qc.scale_fmt);
      qc.expert_dtype = q.value("expert_dtype", qc.expert_dtype);
    }

    const nlohmann::json& tj =
        (j.contains("text_config") && j["text_config"].is_object())
            ? j["text_config"]
            : j;
    {
      auto& tc = cfg.text_config;
      tc.model_type = tj.value("model_type", tc.model_type);
      tc.vocab_size = tj.value("vocab_size", tc.vocab_size);
      tc.hidden_size = tj.value("hidden_size", tc.hidden_size);
      tc.moe_intermediate_size =
          tj.value("moe_intermediate_size", tc.moe_intermediate_size);
      tc.num_hidden_layers =
          tj.value("num_hidden_layers", tc.num_hidden_layers);
      tc.num_attention_heads =
          tj.value("num_attention_heads", tc.num_attention_heads);
      tc.num_key_value_heads =
          tj.value("num_key_value_heads", tc.num_key_value_heads);
      tc.head_dim = tj.value("head_dim", tc.head_dim);
      tc.qk_rope_head_dim = tj.value("qk_rope_head_dim", tc.qk_rope_head_dim);
      tc.q_lora_rank = tj.value("q_lora_rank", tc.q_lora_rank);
      tc.o_lora_rank = tj.value("o_lora_rank", tc.o_lora_rank);
      tc.o_groups = tj.value("o_groups", tc.o_groups);
      tc.hidden_act = tj.value("hidden_act", tc.hidden_act);
      tc.swiglu_limit = tj.value("swiglu_limit", tc.swiglu_limit);
      tc.rms_norm_eps = tj.value("rms_norm_eps", tc.rms_norm_eps);
      tc.attention_bias = tj.value("attention_bias", tc.attention_bias);
      tc.attention_dropout = tj.value("attention_dropout", tc.attention_dropout);
      tc.initializer_range = tj.value("initializer_range", tc.initializer_range);
      tc.use_cache = tj.value("use_cache", tc.use_cache);
      tc.tie_word_embeddings =
          tj.value("tie_word_embeddings", tc.tie_word_embeddings);
      tc.max_position_embeddings =
          tj.value("max_position_embeddings", tc.max_position_embeddings);
      tc.rope_theta = tj.value("rope_theta", tc.rope_theta);

      if (tj.contains("rope_scaling") && tj["rope_scaling"].is_object()) {
        const auto& rs = tj["rope_scaling"];
        tc.rope_scaling.rope_type =
            rs.value("rope_type", tc.rope_scaling.rope_type);
        tc.rope_scaling.factor = rs.value("factor", tc.rope_scaling.factor);
        tc.rope_scaling.beta_fast =
            rs.value("beta_fast", tc.rope_scaling.beta_fast);
        tc.rope_scaling.beta_slow =
            rs.value("beta_slow", tc.rope_scaling.beta_slow);
        tc.rope_scaling.original_max_position_embeddings =
            rs.value("original_max_position_embeddings",
                     tc.rope_scaling.original_max_position_embeddings);
      }

      tc.n_routed_experts = tj.value("n_routed_experts", tc.n_routed_experts);
      tc.n_shared_experts = tj.value("n_shared_experts", tc.n_shared_experts);
      tc.num_experts_per_tok =
          tj.value("num_experts_per_tok", tc.num_experts_per_tok);
      tc.scoring_func = tj.value("scoring_func", tc.scoring_func);
      tc.topk_method = tj.value("topk_method", tc.topk_method);
      tc.norm_topk_prob = tj.value("norm_topk_prob", tc.norm_topk_prob);
      tc.routed_scaling_factor =
          tj.value("routed_scaling_factor", tc.routed_scaling_factor);

      tc.sliding_window = tj.value("sliding_window", tc.sliding_window);
      if (tj.contains("compress_ratios") && tj["compress_ratios"].is_array()) {
        tc.compress_ratios = tj["compress_ratios"].get<std::vector<int>>();
      }
      tc.compress_rope_theta =
          tj.value("compress_rope_theta", tc.compress_rope_theta);
      if (tj.contains("kv_source_layer_ids") &&
          tj["kv_source_layer_ids"].is_array()) {
        tc.kv_source_layer_ids =
            tj["kv_source_layer_ids"].get<std::vector<int>>();
      }
      if (tj.contains("index_source_layer_ids") &&
          tj["index_source_layer_ids"].is_array()) {
        tc.index_source_layer_ids =
            tj["index_source_layer_ids"].get<std::vector<int>>();
      }
      tc.index_n_heads = tj.value("index_n_heads", tc.index_n_heads);
      tc.index_head_dim = tj.value("index_head_dim", tc.index_head_dim);
      tc.index_topk = tj.value("index_topk", tc.index_topk);
      tc.candidate_source_layer_id =
          tj.value("candidate_source_layer_id", tc.candidate_source_layer_id);
      tc.candidate_topk_blocks =
          tj.value("candidate_topk_blocks", tc.candidate_topk_blocks);
      tc.candidate_block_size =
          tj.value("candidate_block_size", tc.candidate_block_size);

      tc.hc_mult = tj.value("hc_mult", tc.hc_mult);
      tc.hc_sinkhorn_iters =
          tj.value("hc_sinkhorn_iters", tc.hc_sinkhorn_iters);
      tc.hc_eps = tj.value("hc_eps", tc.hc_eps);

      if (tj.contains("engram_layer_ids") && tj["engram_layer_ids"].is_array()) {
        tc.engram_layer_ids = tj["engram_layer_ids"].get<std::vector<int>>();
      }
      if (tj.contains("engram_num_embeddings") &&
          tj["engram_num_embeddings"].is_array()) {
        tc.engram_num_embeddings =
            tj["engram_num_embeddings"].get<std::vector<int64_t>>();
      }
      tc.engram_max_ngram_size =
          tj.value("engram_max_ngram_size", tc.engram_max_ngram_size);
      tc.engram_vocab_size =
          tj.value("engram_vocab_size", tc.engram_vocab_size);
      tc.engram_n_heads = tj.value("engram_n_heads", tc.engram_n_heads);
      tc.engram_head_dim = tj.value("engram_head_dim", tc.engram_head_dim);
      tc.engram_pad_token_id =
          tj.value("engram_pad_token_id", tc.engram_pad_token_id);
      tc.engram_compressed_vocab_size = tj.value(
          "engram_compressed_vocab_size", tc.engram_compressed_vocab_size);

      tc.num_nextn_predict_layers =
          tj.value("num_nextn_predict_layers", tc.num_nextn_predict_layers);
      tc.dspark_block_size =
          tj.value("dspark_block_size", tc.dspark_block_size);
      tc.dspark_noise_token_id =
          tj.value("dspark_noise_token_id", tc.dspark_noise_token_id);
      if (tj.contains("dspark_target_layer_ids") &&
          tj["dspark_target_layer_ids"].is_array()) {
        tc.dspark_target_layer_ids =
            tj["dspark_target_layer_ids"].get<std::vector<int>>();
      }
      tc.dspark_markov_rank =
          tj.value("dspark_markov_rank", tc.dspark_markov_rank);
      tc.dspark_n_routed_experts =
          tj.value("dspark_n_routed_experts", tc.dspark_n_routed_experts);
      tc.dspark_num_experts_per_tok =
          tj.value("dspark_num_experts_per_tok", tc.dspark_num_experts_per_tok);
    }

    if (j.contains("vision_config") && j["vision_config"].is_object()) {
      const auto& vj = j["vision_config"];
      auto& vc = cfg.vision_config;
      vc.model_type = vj.value("model_type", vc.model_type);
      vc.num_hidden_layers =
          vj.value("num_hidden_layers", vc.num_hidden_layers);
      vc.hidden_size = vj.value("hidden_size", vc.hidden_size);
      vc.num_attention_heads =
          vj.value("num_attention_heads", vc.num_attention_heads);
      vc.intermediate_size =
          vj.value("intermediate_size", vc.intermediate_size);
      vc.patch_size = vj.value("patch_size", vc.patch_size);
      vc.rope_theta = vj.value("rope_theta", vc.rope_theta);
      vc.downsample_ratio = vj.value("downsample_ratio", vc.downsample_ratio);
      vc.max_image_tokens = vj.value("max_image_tokens", vc.max_image_tokens);
      vc.min_pixels = vj.value("min_pixels", vc.min_pixels);
      if (vj.contains("max_wh_ratio") && !vj["max_wh_ratio"].is_null()) {
        vc.max_wh_ratio = vj["max_wh_ratio"].get<double>();
      } else {
        vc.max_wh_ratio = std::nullopt;
      }
    } else {
      cfg.vision_config.num_hidden_layers = 0;
    }

    cfg.validate();
    return cfg;
  }

  static Dsv41Config from_json_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::invalid_argument("cannot open config.json: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return from_json(nlohmann::json::parse(ss.str()));
  }

  static Dsv41Config from_model_dir(const std::string& model_dir) {
    return from_json_file(model_dir + "/config.json");
  }

  void validate() const {
    const auto& tc = text_config;
    if (tc.hidden_size <= 0 || tc.num_hidden_layers <= 0) {
      throw std::invalid_argument("Dsv41Config: invalid hidden_size/num_hidden_layers");
    }
    if (tc.num_attention_heads % tc.o_groups != 0) {
      throw std::invalid_argument("Dsv41Config: num_attention_heads must divide by o_groups");
    }
    if (tc.engram_layer_ids.size() != tc.engram_num_embeddings.size()) {
      throw std::invalid_argument(
          "Dsv41Config: engram_layer_ids / engram_num_embeddings size mismatch");
    }
    if (!tc.compress_ratios.empty() &&
        static_cast<int>(tc.compress_ratios.size()) < tc.num_hidden_layers) {
      throw std::invalid_argument(
          "Dsv41Config: compress_ratios shorter than num_hidden_layers");
    }
    if (vision_config.enabled()) {
      if (vision_config.hidden_size % vision_config.num_attention_heads != 0) {
        throw std::invalid_argument(
            "Dsv41Config: vision hidden_size must divide by num_attention_heads");
      }
      if (vision_config.patch_size <= 0 || vision_config.downsample_ratio <= 0) {
        throw std::invalid_argument("Dsv41Config: invalid vision patch/downsample");
      }
    }
  }
};

}  // namespace umminfer::deepseek_v41
