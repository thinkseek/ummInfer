// SPDX-License-Identifier: Apache-2.0
// CPU-only tests for MiniCPM-o config parsing, duplex special tokens and the
// KV cache layout. No CUDA, no model weights: runs on macOS and Linux CI.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>

#include "minicpmo_config.hpp"
#include "minicpmo_llm.hpp"  // must parse host-side with an incomplete bf16 type

using umminfer::minicpmo::KvLayout;
using umminfer::minicpmo::MinicpmoConfig;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                           \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_failures;                                                            \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " #cond << "\n";\
    }                                                                          \
  } while (0)

std::string read_file(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void write_file(const std::filesystem::path& p, const std::string& content) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f << content;
}

std::filesystem::path make_fixture() {
  auto base = std::filesystem::temp_directory_path() /
              ("w129_minicpmo_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(base);
  std::filesystem::create_directories(base);

  write_file(base / "config.json", R"JSON(
{
  "model_type": "minicpmo",
  "hidden_size": 4096,
  "intermediate_size": 12288,
  "num_hidden_layers": 36,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "vocab_size": 151748,
  "max_position_embeddings": 40960,
  "rms_norm_eps": 1e-6,
  "rope_theta": 1000000,
  "tie_word_embeddings": false,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "hidden_act": "silu",
  "audio_pool_step": 5,
  "query_num": 64,
  "audio_config": {
    "model_type": "whisper", "d_model": 1024, "num_hidden_layers": 24,
    "encoder_attention_heads": 16, "encoder_ffn_dim": 4096,
    "num_mel_bins": 80, "decoder_layers": 24,
    "decoder_attention_heads": 16, "decoder_ffn_dim": 4096,
    "max_source_positions": 1500, "vocab_size": 51865
  },
  "vision_config": {
    "model_type": "siglip_vision_model", "hidden_size": 1152,
    "num_hidden_layers": 27, "num_attention_heads": 16,
    "intermediate_size": 4304, "patch_size": 14, "image_size": 980,
    "layer_norm_eps": 1e-6
  },
  "tts_config": {
    "model_type": "minicpmtts", "hidden_size": 768, "llm_hidden_size": 4096,
    "num_hidden_layers": 20, "num_attention_heads": 12,
    "num_key_value_heads": 12, "intermediate_size": 3072,
    "max_position_embeddings": 4096, "num_audio_tokens": 6562,
    "num_text_tokens": 152064, "audio_bos_token_id": 151687,
    "text_eos_token_id": 151692, "audio_tokenizer_sample_rate": 16000,
    "window_size": 2
  },
  "slice_config": {"max_slice_nums": 1, "scale_resolution": 448}
}
)JSON");

  write_file(base / "added_tokens.json", R"JSON(
{"<|im_start|>": 151644, "<|im_end|>": 151645, "<|endoftext|>": 151643,
 "<|audio_start|>": 151697, "<|audio_end|>": 151699, "<|audio|>": 151698,
 "<|interrupt|>": 151707, "<|listen|>": 151705, "<|speak|>": 151706,
 "<|vad_start|>": 151708, "<|vad_end|>": 151709,
 "<|turn_bos|>": 151716, "<|turn_eos|>": 151717}
)JSON");

  // tokenizer_config carries added_tokens_decoder for the rest.
  write_file(base / "tokenizer_config.json", R"JSON(
{
  "chat_template": "TEMPLATE",
  "added_tokens_decoder": {
    "151652": {"content": "<|vision_start|>"},
    "151653": {"content": "<|vision_end|>"},
    "151654": {"content": "<|vision_pad|>"},
    "151655": {"content": "<|image_pad|>"},
    "151656": {"content": "<|video_pad|>"},
    "151718": {"content": "<|chunk_eos|>"},
    "151719": {"content": "<|chunk_bos|>"},
    "151703": {"content": "<|tts_bos|>"},
    "151704": {"content": "<|tts_eos|>"}
  }
}
)JSON");
  return base;
}

void test_config_and_tokens() {
  auto dir = make_fixture();
  MinicpmoConfig c = MinicpmoConfig::load(dir.string());

  CHECK(c.llm.num_hidden_layers == 36);
  CHECK(c.llm.hidden_size == 4096);
  CHECK(c.llm.intermediate_size == 12288);
  CHECK(c.llm.num_attention_heads == 32);
  CHECK(c.llm.num_key_value_heads == 8);
  CHECK(c.llm.head_dim == 128);
  CHECK(c.llm.vocab_size == 151748);
  CHECK(c.llm.max_position_embeddings == 40960);
  CHECK(std::abs(c.llm.rms_norm_eps - 1e-6f) < 1e-12f);
  CHECK(std::abs(c.llm.rope_theta - 1e6f) < 1.0f);
  CHECK(!c.llm.tie_word_embeddings);
  CHECK(c.llm.bos_token_id == 151643);
  CHECK(c.llm.eos_token_id == 151645);
  CHECK(c.llm.q_out() == 4096);
  CHECK(c.llm.kv_out() == 1024);
  CHECK(c.llm.group_size() == 4);

  CHECK(c.audio.d_model == 1024);
  CHECK(c.audio.encoder_layers == 24);
  CHECK(c.audio.encoder_heads == 16);
  CHECK(c.audio.num_mel_bins == 80);
  CHECK(c.audio.audio_pool_step == 5);

  CHECK(c.vision.hidden_size == 1152);
  CHECK(c.vision.num_hidden_layers == 27);
  CHECK(c.vision.patch_size == 14);
  CHECK(c.vision.image_size == 980);
  CHECK(c.vision.query_num == 64);
  CHECK(c.vision.slice_max_nums == 1);
  CHECK(c.vision.slice_resolution == 448);

  CHECK(c.tts.hidden_size == 768);
  CHECK(c.tts.llm_hidden_size == 4096);
  CHECK(c.tts.num_audio_tokens == 6562);
  CHECK(c.tts.audio_bos_token_id == 151687);
  CHECK(c.tts.text_eos_token_id == 151692);
  CHECK(c.tts.sample_rate == 16000);

  CHECK(c.chat_template == "TEMPLATE");

  // added_tokens.json path.
  CHECK(c.special_id("<|im_start|>") == 151644);
  CHECK(c.special_id("<|im_end|>") == 151645);
  CHECK(c.special_id("<|interrupt|>") == 151707);
  CHECK(c.special_id("<|listen|>") == 151705);
  CHECK(c.special_id("<|speak|>") == 151706);
  CHECK(c.special_id("<|turn_bos|>") == 151716);
  CHECK(c.special_id("<|turn_eos|>") == 151717);
  // tokenizer_config fallback path.
  CHECK(c.special_id("<|vision_start|>") == 151652);
  CHECK(c.special_id("<|image_pad|>") == 151655);
  CHECK(c.special_id("<|video_pad|>") == 151656);
  CHECK(c.special_id("<|chunk_bos|>") == 151719);
  CHECK(c.special_id("<|tts_eos|>") == 151704);
  CHECK(c.special_id("<|does_not_exist|>") == -1);

  // Bound duplex struct.
  CHECK(c.duplex.im_start == 151644);
  CHECK(c.duplex.im_end == 151645);
  CHECK(c.duplex.audio_start == 151697);
  CHECK(c.duplex.listen == 151705);
  CHECK(c.duplex.speak == 151706);
  CHECK(c.duplex.interrupt == 151707);
  CHECK(c.duplex.vad_start == 151708);
  CHECK(c.duplex.turn_eos == 151717);
  CHECK(c.duplex.vision_pad == 151654);
  CHECK(c.duplex.chunk_eos == 151718);

  std::filesystem::remove_all(dir);
}

void test_missing_config_throws() {
  auto dir = std::filesystem::temp_directory_path() /
             ("w129_minicpmo_missing_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  bool threw = false;
  try {
    MinicpmoConfig::load(dir.string());
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
  std::filesystem::remove_all(dir);
}

void test_kv_layout() {
  KvLayout k{36, 8, 40960, 128};
  CHECK(k.head_elements() == 40960ULL * 128);
  CHECK(k.layer_elements() == 8ULL * 40960 * 128);
  CHECK(k.total_elements() == 36ULL * 8 * 40960 * 128);

  CHECK(k.offset(0, 0, 0) == 0);
  CHECK(k.offset(0, 0, 1) == 128);
  CHECK(k.offset(0, 0, 40959) == (40959ULL * 128));
  CHECK(k.offset(0, 1, 0) == 40960ULL * 128);
  CHECK(k.offset(1, 0, 0) == 8ULL * 40960 * 128);
  // Last element of the whole cache.
  CHECK(k.offset(35, 7, 40959) + 127 == k.total_elements() - 1);

  MinicpmoConfig c;
  c.llm.num_hidden_layers = 36;
  c.llm.num_key_value_heads = 8;
  c.llm.head_dim = 128;
  KvLayout k2 = c.kv_layout(32768);
  CHECK(k2.max_seq == 32768);
  CHECK(k2.offset(2, 3, 100) ==
        (2ULL * 8 + 3) * 32768 * 128 + 100ULL * 128);
}

// Optional real-checkpoint validation on a Linux/GPU host.
void test_real_model_if_present() {
  const char* root = std::getenv("MINICPMO_MODEL_DIR");
  if (!root || !*root) {
    std::cout << "SKIP real model config (MINICPMO_MODEL_DIR unset)\n";
    return;
  }
  MinicpmoConfig c = MinicpmoConfig::load(root);
  CHECK(c.llm.num_hidden_layers == 36);
  CHECK(c.llm.hidden_size == 4096);
  CHECK(c.llm.num_attention_heads == 32);
  CHECK(c.llm.num_key_value_heads == 8);
  CHECK(c.llm.head_dim == 128);
  CHECK(c.llm.vocab_size == 151748);
  CHECK(c.duplex.interrupt == 151707);
  CHECK(c.duplex.listen == 151705);
  CHECK(c.duplex.speak == 151706);
  CHECK(c.duplex.spk_bos == 151700);
  CHECK(c.duplex.spk_eos == 151702);
  CHECK(c.duplex.chunk_tts_bos == 151720);
  CHECK(c.duplex.chunk_tts_eos == 151721);
  CHECK(c.duplex.tts_pad == 151722);
  CHECK(c.duplex.emotion_start == 151710);
  CHECK(c.special_id("<|turn_bos|>") == 151716);
  CHECK(c.audio.encoder_layers == 24);
  CHECK(c.vision.num_hidden_layers == 27);
  CHECK(c.tts.num_hidden_layers == 20);
  std::cout << "real model config validated at " << root << "\n";
}

}  // namespace

int main() {
  test_config_and_tokens();
  test_missing_config_throws();
  test_kv_layout();
  test_real_model_if_present();
  std::cout << "minicpmo_host_test: " << (g_checks - g_failures) << "/"
            << g_checks << " checks passed\n";
  return g_failures == 0 ? 0 : 1;
}
