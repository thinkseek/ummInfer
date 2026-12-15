// SPDX-License-Identifier: Apache-2.0
// MiniCPM-o 4.5 repository cognition: this is the shared, CUDA-free config
// parser for the W129 native slices. It covers the Qwen3-8B LLM (the W129-1
// backbone), the Whisper audio encoder, the SigLIP vision tower and the
// MiniCPM-TTS head, plus the duplex special-token id table.
#pragma once

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace umminfer::minicpmo {

// ---- LLM (Qwen3-8B, safetensors prefix "llm.") ---------------------------
struct MinicpmoLlmConfig {
  int num_hidden_layers = 36;
  int hidden_size = 4096;
  int intermediate_size = 12288;
  int num_attention_heads = 32;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int vocab_size = 151748;
  int max_position_embeddings = 40960;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1e6f;
  bool tie_word_embeddings = false;
  int bos_token_id = 151643;
  int eos_token_id = 151645;
  std::string hidden_act = "silu";

  int q_head_dim() const { return head_dim; }
  int q_out() const { return num_attention_heads * head_dim; }
  int kv_out() const { return num_key_value_heads * head_dim; }
  int group_size() const { return num_attention_heads / num_key_value_heads; }
};

// ---- Audio (Whisper-medium encoder, prefix "audio.") ---------------------
struct MinicpmoAudioConfig {
  std::string model_type;
  int d_model = 1024;
  int encoder_layers = 24;
  int encoder_heads = 16;
  int encoder_ffn_dim = 4096;
  int num_mel_bins = 80;
  int decoder_layers = 24;
  int decoder_heads = 16;
  int decoder_ffn_dim = 4096;
  int max_source_positions = 1500;
  int vocab_size = 51865;
  int bos_token_id = 50257;
  int eos_token_id = 50257;
  int audio_pool_step = 5;  // top-level audio_pool_step
};

// ---- Vision (SigLIP, prefix "vision.") ------------------------------------
struct MinicpmoVisionConfig {
  std::string model_type;
  int hidden_size = 1152;
  int num_hidden_layers = 27;
  int num_attention_heads = 16;
  int intermediate_size = 4304;
  int patch_size = 14;
  int image_size = 980;
  float layer_norm_eps = 1e-6f;
  // Top-level vision knobs.
  int query_num = 64;
  int slice_max_nums = 1;
  int slice_resolution = 448;
};

// ---- TTS (MiniCPM-TTS / S3 tokenizer, prefix "tts.") ----------------------
struct MinicpmoTtsConfig {
  std::string model_type;
  int hidden_size = 768;
  int llm_hidden_size = 4096;
  int num_hidden_layers = 20;
  int num_attention_heads = 12;
  int num_key_value_heads = 12;
  int intermediate_size = 3072;
  int max_position_embeddings = 4096;
  int num_audio_tokens = 6562;
  int num_text_tokens = 152064;
  int audio_bos_token_id = 151687;
  int text_eos_token_id = 151692;
  int sample_rate = 16000;
  int window_size = 2;
};

// Duplex / control special tokens used by the full-duplex wiring. Every id is
// -1 when the checkpoint does not declare the token.
struct DuplexTokenIds {
  int im_start = -1;       // <|im_start|> 151644
  int im_end = -1;         // <|im_end|> 151645
  int endoftext = -1;      // <|endoftext|> 151643
  int audio_start = -1;    // <|audio_start|> 151697
  int audio_end = -1;      // <|audio_end|> 151699
  int audio_pad = -1;      // <|audio|> 151698
  int vision_start = -1;   // <|vision_start|> 151652
  int vision_end = -1;     // <|vision_end|> 151653
  int vision_pad = -1;     // <|vision_pad|> 151654
  int image_pad = -1;      // <|image_pad|> 151655
  int video_pad = -1;      // <|video_pad|> 151656
  int listen = -1;         // <|listen|> 151705
  int speak = -1;          // <|speak|> 151706
  int interrupt = -1;     // <|interrupt|> 151707
  int vad_start = -1;     // <|vad_start|> 151708
  int vad_end = -1;        // <|vad_end|> 151709
  int turn_bos = -1;       // <|turn_bos|> 151716
  int turn_eos = -1;       // <|turn_eos|> 151717
  int chunk_bos = -1;      // <|chunk_bos|> 151719
  int chunk_eos = -1;      // <|chunk_eos|> 151718
  int chunk_tts_bos = -1;  // <|chunk_tts_bos|> 151720
  int chunk_tts_eos = -1;  // <|chunk_tts_eos|> 151721
  int tts_pad = -1;        // <|tts_pad|> 151722
  int tts_bos = -1;        // <|tts_bos|> 151703
  int tts_eos = -1;        // <|tts_eos|> 151704
  int spk_bos = -1;        // <|spk_bos|> 151700
  int spk = -1;            // <|spk|> 151701
  int spk_eos = -1;        // <|spk_eos|> 151702
  int emotion_start = -1;  // <|emotion_start|> 151710
  int emotion_end = -1;    // <|emotion_end|> 151711
  int speed_start = -1;     // <|speed_start|> 151712
  int speed_end = -1;      // <|speed_end|> 151713
  int pitch_start = -1;     // <|pitch_start|> 151714
  int pitch_end = -1;       // <|pitch_end|> 151715
};

// Row-major BF16 KV cache geometry. Offset arithmetic is shared by the engine
// and the host tests so the layout cannot drift.
struct KvLayout {
  int num_layers = 36;
  int num_kv_heads = 8;
  int max_seq = 40960;  // matches the MiniCPM-o 4.5 max_position_embeddings
  int head_dim = 128;

  size_t head_elements() const { return static_cast<size_t>(max_seq) * head_dim; }
  size_t layer_elements() const {
    return static_cast<size_t>(num_kv_heads) * head_elements();
  }
  size_t total_elements() const {
    return static_cast<size_t>(num_layers) * layer_elements();
  }
  // Element offset of K/V head `head`, position `pos`, dimension 0.
  size_t offset(int layer, int head, int pos) const {
    return (static_cast<size_t>(layer) * num_kv_heads + head) * head_elements() +
           static_cast<size_t>(pos) * head_dim;
  }
};

struct MinicpmoConfig {
  MinicpmoLlmConfig llm;
  MinicpmoAudioConfig audio;
  MinicpmoVisionConfig vision;
  MinicpmoTtsConfig tts;
  DuplexTokenIds duplex;

  // Literal token text -> id, merged from added_tokens.json and
  // tokenizer_config.json added_tokens_decoder.
  std::unordered_map<std::string, int> special_tokens;
  std::string chat_template;
  std::string model_type;

  int special_id(const std::string& token) const {
    auto it = special_tokens.find(token);
    return it == special_tokens.end() ? -1 : it->second;
  }

  KvLayout kv_layout(int max_seq) const {
    return KvLayout{llm.num_hidden_layers, llm.num_key_value_heads, max_seq,
                    llm.head_dim};
  }

  // Parse config.json plus the token-id sidecars. Missing optional files are
  // tolerated; config.json itself must exist.
  static MinicpmoConfig load(const std::string& model_dir) {
    namespace fs = std::filesystem;
    MinicpmoConfig c;
    const fs::path dir(model_dir);

    nlohmann::json root = read_json(dir / "config.json");
    c.model_type = root.value("model_type", std::string("minicpmo"));

    auto& L = c.llm;
    L.num_hidden_layers = root.value("num_hidden_layers", L.num_hidden_layers);
    L.hidden_size = root.value("hidden_size", L.hidden_size);
    L.intermediate_size = root.value("intermediate_size", L.intermediate_size);
    L.num_attention_heads = root.value("num_attention_heads", L.num_attention_heads);
    L.num_key_value_heads = root.value("num_key_value_heads", L.num_key_value_heads);
    L.head_dim = root.value("head_dim", L.head_dim);
    L.vocab_size = root.value("vocab_size", L.vocab_size);
    L.max_position_embeddings =
        root.value("max_position_embeddings", L.max_position_embeddings);
    L.rms_norm_eps = root.value("rms_norm_eps", L.rms_norm_eps);
    // transformers >=5 stores rope theta under rope_parameters.
    if (root.contains("rope_theta") && root["rope_theta"].is_number())
      L.rope_theta = root["rope_theta"].get<float>();
    else if (root.contains("rope_parameters") && root["rope_parameters"].is_object())
      L.rope_theta = root["rope_parameters"].value("rope_theta", L.rope_theta);
    L.tie_word_embeddings = root.value("tie_word_embeddings", L.tie_word_embeddings);
    L.bos_token_id = root.value("bos_token_id", L.bos_token_id);
    L.eos_token_id = root.value("eos_token_id", L.eos_token_id);
    L.hidden_act = root.value("hidden_act", L.hidden_act);

    c.audio.audio_pool_step = root.value("audio_pool_step", c.audio.audio_pool_step);
    if (root.contains("audio_config") && root["audio_config"].is_object()) {
      const auto& a = root["audio_config"];
      auto& A = c.audio;
      A.model_type = a.value("model_type", std::string("whisper"));
      A.d_model = a.value("d_model", A.d_model);
      A.encoder_layers = a.value("encoder_layers", a.value("num_hidden_layers", A.encoder_layers));
      A.encoder_heads = a.value("encoder_attention_heads", A.encoder_heads);
      A.encoder_ffn_dim = a.value("encoder_ffn_dim", A.encoder_ffn_dim);
      A.num_mel_bins = a.value("num_mel_bins", A.num_mel_bins);
      A.decoder_layers = a.value("decoder_layers", A.decoder_layers);
      A.decoder_heads = a.value("decoder_attention_heads", A.decoder_heads);
      A.decoder_ffn_dim = a.value("decoder_ffn_dim", A.decoder_ffn_dim);
      A.max_source_positions = a.value("max_source_positions", A.max_source_positions);
      A.vocab_size = a.value("vocab_size", A.vocab_size);
      A.bos_token_id = a.value("bos_token_id", A.bos_token_id);
      A.eos_token_id = a.value("eos_token_id", A.eos_token_id);
    }

    if (root.contains("vision_config") && root["vision_config"].is_object()) {
      const auto& v = root["vision_config"];
      auto& V = c.vision;
      V.model_type = v.value("model_type", std::string("siglip_vision_model"));
      V.hidden_size = v.value("hidden_size", V.hidden_size);
      V.num_hidden_layers = v.value("num_hidden_layers", V.num_hidden_layers);
      V.num_attention_heads = v.value("num_attention_heads", V.num_attention_heads);
      V.intermediate_size = v.value("intermediate_size", V.intermediate_size);
      V.patch_size = v.value("patch_size", V.patch_size);
      V.image_size = v.value("image_size", V.image_size);
      V.layer_norm_eps = v.value("layer_norm_eps", V.layer_norm_eps);
      V.query_num = root.value("query_num", V.query_num);
      if (root.contains("slice_config") && root["slice_config"].is_object()) {
        V.slice_max_nums = root["slice_config"].value("max_slice_nums", V.slice_max_nums);
        V.slice_resolution =
            root["slice_config"].value("scale_resolution", V.slice_resolution);
      }
    }

    if (root.contains("tts_config") && root["tts_config"].is_object()) {
      const auto& t = root["tts_config"];
      auto& T = c.tts;
      T.model_type = t.value("model_type", std::string("minicpmtts"));
      T.hidden_size = t.value("hidden_size", T.hidden_size);
      T.llm_hidden_size = t.value("llm_hidden_size", T.llm_hidden_size);
      T.num_hidden_layers = t.value("num_hidden_layers", T.num_hidden_layers);
      T.num_attention_heads = t.value("num_attention_heads", T.num_attention_heads);
      T.num_key_value_heads = t.value("num_key_value_heads", T.num_key_value_heads);
      T.intermediate_size = t.value("intermediate_size", T.intermediate_size);
      T.max_position_embeddings =
          t.value("max_position_embeddings", T.max_position_embeddings);
      T.num_audio_tokens = t.value("num_audio_tokens", T.num_audio_tokens);
      T.num_text_tokens = t.value("num_text_tokens", T.num_text_tokens);
      T.audio_bos_token_id = t.value("audio_bos_token_id", T.audio_bos_token_id);
      T.text_eos_token_id = t.value("text_eos_token_id", T.text_eos_token_id);
      T.sample_rate = t.value("audio_tokenizer_sample_rate", T.sample_rate);
      T.window_size = t.value("window_size", T.window_size);
    }

    // Token sidecars. added_tokens.json is the authoritative literal->id map.
    merge_added_tokens(c, dir / "added_tokens.json");
    merge_tokenizer_config(c, dir / "tokenizer_config.json");
    bind_duplex(c);
    return c;
  }

 private:
  static nlohmann::json read_json(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::invalid_argument("minicpmo config: cannot open " + p.string());
    try {
      return nlohmann::json::parse(f);
    } catch (const std::exception& e) {
      throw std::invalid_argument("minicpmo config: bad JSON in " + p.string() +
                                 ": " + e.what());
    }
  }

  static void merge_added_tokens(MinicpmoConfig& c, const std::filesystem::path& p) {
    if (!std::filesystem::exists(p)) return;
    nlohmann::json j = read_json(p);
    if (!j.is_object()) return;
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (it.value().is_number_integer())
        c.special_tokens[it.key()] = it.value().get<int>();
    }
  }

  // tokenizer_config.json: added_tokens_decoder is {"<id>": {"content": ...}}.
  static void merge_tokenizer_config(MinicpmoConfig& c, const std::filesystem::path& p) {
    if (!std::filesystem::exists(p)) return;
    nlohmann::json j = read_json(p);
    if (j.contains("chat_template") && j["chat_template"].is_string())
      c.chat_template = j["chat_template"].get<std::string>();
    if (!j.contains("added_tokens_decoder") || !j["added_tokens_decoder"].is_object())
      return;
    for (auto it = j["added_tokens_decoder"].begin();
         it != j["added_tokens_decoder"].end(); ++it) {
      if (!it.value().is_object() || !it.value().contains("content")) continue;
      const std::string content = it.value()["content"].get<std::string>();
      int id = -1;
      try {
        id = std::stoi(it.key());
      } catch (...) {
        continue;
      }
      // added_tokens.json wins; fill only absent entries.
      if (c.special_tokens.find(content) == c.special_tokens.end())
        c.special_tokens[content] = id;
    }
  }

  static void bind_duplex(MinicpmoConfig& c) {
    auto& D = c.duplex;
    auto id = [&](const char* t) { return c.special_id(t); };
    D.im_start = id("<|im_start|>");
    D.im_end = id("<|im_end|>");
    D.endoftext = id("<|endoftext|>");
    D.audio_start = id("<|audio_start|>");
    D.audio_end = id("<|audio_end|>");
    D.audio_pad = id("<|audio|>");
    D.vision_start = id("<|vision_start|>");
    D.vision_end = id("<|vision_end|>");
    D.vision_pad = id("<|vision_pad|>");
    D.image_pad = id("<|image_pad|>");
    D.video_pad = id("<|video_pad|>");
    D.listen = id("<|listen|>");
    D.speak = id("<|speak|>");
    D.interrupt = id("<|interrupt|>");
    D.vad_start = id("<|vad_start|>");
    D.vad_end = id("<|vad_end|>");
    D.turn_bos = id("<|turn_bos|>");
    D.turn_eos = id("<|turn_eos|>");
    D.chunk_bos = id("<|chunk_bos|>");
    D.chunk_eos = id("<|chunk_eos|>");
    D.chunk_tts_bos = id("<|chunk_tts_bos|>");
    D.chunk_tts_eos = id("<|chunk_tts_eos|>");
    D.tts_pad = id("<|tts_pad|>");
    D.tts_bos = id("<|tts_bos|>");
    D.tts_eos = id("<|tts_eos|>");
    D.spk_bos = id("<|spk_bos|>");
    D.spk = id("<|spk|>");
    D.spk_eos = id("<|spk_eos|>");
    D.emotion_start = id("<|emotion_start|>");
    D.emotion_end = id("<|emotion_end|>");
    D.speed_start = id("<|speed_start|>");
    D.speed_end = id("<|speed_end|>");
    D.pitch_start = id("<|pitch_start|>");
    D.pitch_end = id("<|pitch_end|>");
  }
};

}  // namespace umminfer::minicpmo
