// SPDX-License-Identifier: Apache-2.0
#include "minicpmo_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "common/qwen_bpe_tokenizer.hpp"

namespace umminfer::minicpmo {

using json = nlohmann::json;
using native_common::Qwen2BpeCore;
using native_common::QwenBpeTokenizerSource;

namespace {

std::string read_text(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::invalid_argument("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

bool file_exists(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return f.good();
}

// Serialize a HuggingFace fast tokenizer.json into the three buffers
// Qwen2BpeCore consumes. model.merges entries are [left, right] pairs in
// MiniCPM-o 4.5; accept the legacy "left right" string form too.
QwenBpeTokenizerSource source_from_tokenizer_json(const std::string& path) {
  const json root = json::parse(read_text(path));
  const json& model = root.at("model");

  QwenBpeTokenizerSource src;
  src.vocab_json = model.at("vocab").dump();

  std::ostringstream merges;
  for (const auto& entry : model.at("merges")) {
    if (entry.is_array()) {
      if (entry.size() != 2)
        throw std::invalid_argument("tokenizer.json merge pair must have 2 parts");
      merges << entry[0].get<std::string>() << ' '
             << entry[1].get<std::string>() << '\n';
    } else if (entry.is_string()) {
      merges << entry.get<std::string>() << '\n';
    } else {
      throw std::invalid_argument("tokenizer.json merge entry has unsupported type");
    }
  }
  src.merges_txt = merges.str();

  // added_tokens is a list of {id, content, ...}; Qwen2BpeCore reads the
  // tokenizer_config added_tokens_decoder map shape.
  json decoder = json::object();
  for (const auto& tok : root.value("added_tokens", json::array())) {
    const std::string id = std::to_string(tok.at("id").get<int>());
    decoder[id] = json{{"content", tok.at("content").get<std::string>()}};
  }
  src.tokenizer_config_json =
      json{{"added_tokens_decoder", std::move(decoder)}}.dump();
  return src;
}

}  // namespace

MinicpmoTokenizer::MinicpmoTokenizer() = default;
MinicpmoTokenizer::~MinicpmoTokenizer() = default;

std::unique_ptr<MinicpmoTokenizer> MinicpmoTokenizer::load(
    const std::string& model_dir, std::string* error) {
  auto fail = [&](const std::string& msg) -> std::unique_ptr<MinicpmoTokenizer> {
    if (error != nullptr) *error = msg;
    return nullptr;
  };
  try {
    QwenBpeTokenizerSource source;
    bool fast = false;
    const std::string fast_path = model_dir + "/tokenizer.json";
    if (file_exists(fast_path)) {
      source = source_from_tokenizer_json(fast_path);
      fast = true;
    } else {
      source = QwenBpeTokenizerSource::from_files(
          model_dir + "/vocab.json", model_dir + "/merges.txt",
          model_dir + "/tokenizer_config.json");
    }
    auto tok = std::unique_ptr<MinicpmoTokenizer>(new MinicpmoTokenizer());
    tok->core_ = std::make_unique<Qwen2BpeCore>(std::move(source));
    tok->fast_json_ = fast;
    return tok;
  } catch (const std::exception& e) {
    return fail(std::string("tokenizer load failed: ") + e.what());
  }
}

std::vector<int> MinicpmoTokenizer::encode(const std::string& utf8_text) const {
  return core_->encode(utf8_text);
}

std::string MinicpmoTokenizer::decode(const std::vector<int>& ids) const {
  return core_->decode(ids);
}

int MinicpmoTokenizer::id_of(const std::string& special_literal) const {
  return core_->id_of(special_literal);
}

bool MinicpmoTokenizer::is_eos(int id) const { return core_->is_eos(id); }

size_t MinicpmoTokenizer::vocab_size() const { return core_->vocab_size(); }

}  // namespace umminfer::minicpmo
