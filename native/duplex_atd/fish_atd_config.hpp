// SPDX-License-Identifier: Apache-2.0
// Strict, dependency-free JSON subset parser and Fish ATD configuration.
#pragma once

#include <cstdint>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fish_atd {

struct Json {
  enum class Type { Null, Bool, Num, Str, Arr, Obj };
  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  const Json& at(const std::string& key) const {
    auto it = obj.find(key);
    if (it == obj.end()) throw std::runtime_error("fish_atd config: missing key '" + key + "'");
    return it->second;
  }
  const Json* find(const std::string& key) const {
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }
  bool has(const std::string& key) const { return obj.count(key) != 0; }
  std::string as_str() const {
    if (type != Type::Str) throw std::runtime_error("fish_atd config: expected string");
    return str;
  }
  double as_num() const {
    if (type != Type::Num) throw std::runtime_error("fish_atd config: expected number");
    return num;
  }
  int as_int() const {
    if (type != Type::Num || !std::isfinite(num))
      throw std::runtime_error("fish_atd config: expected integer");
    return static_cast<int>(num);
  }
  int64_t as_i64() const {
    if (type != Type::Num || !std::isfinite(num))
      throw std::runtime_error("fish_atd config: expected integer");
    return static_cast<int64_t>(num);
  }
  bool as_bool() const {
    if (type != Type::Bool) throw std::runtime_error("fish_atd config: expected bool");
    return b;
  }
};

class JsonParser {
 public:
  static Json parse(const std::string& text) {
    JsonParser p(text);
    p.skip_ws();
    Json v = p.parse_value();
    p.skip_ws();
    if (p.i_ != p.s_.size()) throw p.err("trailing characters");
    return v;
  }
  static Json parse_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("fish_atd: cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse(ss.str());
  }

 private:
  explicit JsonParser(const std::string& s) : s_(s) {}

  [[noreturn]] std::runtime_error err(const std::string& m) const {
    throw std::runtime_error("fish_atd json: " + m + " at byte " + std::to_string(i_));
  }
  void skip_ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' ||
                              s_[i_] == '\r'))
      ++i_;
  }
  char peek() {
    if (i_ >= s_.size()) err("unexpected end");
    return s_[i_];
  }
  Json parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_obj();
    if (c == '[') return parse_arr();
    if (c == '"') {
      Json j;
      j.type = Json::Type::Str;
      j.str = parse_string();
      return j;
    }
    if (c == 't' || c == 'f') return parse_bool();
    if (c == 'n') return parse_null();
    return parse_number();
  }
  Json parse_obj() {
    Json j;
    j.type = Json::Type::Obj;
    ++i_;  // {
    skip_ws();
    if (peek() == '}') {
      ++i_;
      return j;
    }
    while (true) {
      skip_ws();
      if (peek() != '"') err("expected string key");
      std::string key = parse_string();
      skip_ws();
      if (peek() != ':') err("expected ':'");
      ++i_;
      j.obj[key] = parse_value();
      skip_ws();
      char c = peek();
      if (c == ',') {
        ++i_;
        continue;
      }
      if (c == '}') {
        ++i_;
        break;
      }
      err("expected ',' or '}'");
    }
    return j;
  }
  Json parse_arr() {
    Json j;
    j.type = Json::Type::Arr;
    ++i_;  // [
    skip_ws();
    if (peek() == ']') {
      ++i_;
      return j;
    }
    while (true) {
      j.arr.push_back(parse_value());
      skip_ws();
      char c = peek();
      if (c == ',') {
        ++i_;
        continue;
      }
      if (c == ']') {
        ++i_;
        break;
      }
      err("expected ',' or ']'");
    }
    return j;
  }
  std::string parse_string() {
    ++i_;  // opening quote
    std::string out;
    while (i_ < s_.size()) {
      char c = s_[i_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (i_ >= s_.size()) err("bad escape");
        char e = s_[i_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (i_ + 4 > s_.size()) err("bad \\u");
            unsigned code = 0;
            for (int k = 0; k < 4; ++k) {
              char h = s_[i_++];
              code <<= 4;
              if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
              else err("bad hex digit");
            }
            if (code < 0x80) out.push_back(static_cast<char>(code));
            else {  // encode UTF-8 (BMP only, sufficient for token names)
              if (code < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
              } else {
                out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
              }
            }
            break;
          }
          default: err("bad escape char");
        }
      } else {
        out.push_back(c);
      }
    }
    err("unterminated string");
    return {};
  }
  Json parse_bool() {
    if (s_.compare(i_, 4, "true") == 0) {
      i_ += 4;
      Json j;
      j.type = Json::Type::Bool;
      j.b = true;
      return j;
    }
    if (s_.compare(i_, 5, "false") == 0) {
      i_ += 5;
      Json j;
      j.type = Json::Type::Bool;
      j.b = false;
      return j;
    }
    err("bad literal");
    return {};
  }
  Json parse_null() {
    if (s_.compare(i_, 4, "null") == 0) {
      i_ += 4;
      return Json{};
    }
    err("bad literal");
    return {};
  }
  Json parse_number() {
    size_t start = i_;
    if (peek() == '-') ++i_;
    bool digit = false;
    while (i_ < s_.size() && (s_[i_] >= '0' && s_[i_] <= '9')) {
      ++i_;
      digit = true;
    }
    if (i_ < s_.size() && s_[i_] == '.') {
      ++i_;
      while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
    }
    if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
      ++i_;
      if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
      while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
    }
    if (!digit) err("bad number");
    Json j;
    j.type = Json::Type::Num;
    j.num = std::stod(s_.substr(start, i_ - start));
    return j;
  }

  const std::string& s_;
  size_t i_ = 0;
};

// ---- Calibration -----------------------------------------------------------
struct MelCalibration {
  int sample_rate = 16000;
  int n_fft = 400;
  int win_length = 400;
  int hop_length = 160;
  int n_mels = 128;
  double f_min = 0.0;
  double f_max = 8000.0;
  bool center = false;
  double floor = -6.558402478694916;
  double norm_offset = 4.0;
  double norm_scale = 4.0;

  static MelCalibration from_json(const Json& c) {
    MelCalibration m;
    if (const Json* v = c.find("sample_rate")) m.sample_rate = v->as_int();
    if (const Json* v = c.find("n_fft")) m.n_fft = v->as_int();
    if (const Json* v = c.find("win_length")) m.win_length = v->as_int();
    if (const Json* v = c.find("hop_length")) m.hop_length = v->as_int();
    if (const Json* v = c.find("n_mels")) m.n_mels = v->as_int();
    if (const Json* v = c.find("f_min")) m.f_min = v->as_num();
    if (const Json* v = c.find("f_max")) m.f_max = v->as_num();
    if (const Json* v = c.find("center")) m.center = v->as_bool();
    m.floor = c.at("floor").as_num();
    if (const Json* v = c.find("norm_offset")) m.norm_offset = v->as_num();
    if (const Json* v = c.find("norm_scale")) m.norm_scale = v->as_num();
    m.validate();
    return m;
  }
  static MelCalibration load(const std::string& path) {
    return from_json(JsonParser::parse_file(path));
  }
  void validate() const {
    if (sample_rate != 16000 || n_fft != 400 || win_length != 400 || hop_length != 160 ||
        n_mels != 128)
      throw std::runtime_error("fish_atd: unsupported fixed mel geometry");
    if (center) throw std::runtime_error("fish_atd: center must be false");
    for (double v : {f_min, f_max, floor, norm_offset, norm_scale})
      if (!std::isfinite(v)) throw std::runtime_error("fish_atd: non-finite calibration value");
    if (!(0.0 <= f_min && f_min < f_max && f_max <= sample_rate / 2.0))
      throw std::runtime_error("fish_atd: invalid mel frequency bounds");
    if (norm_scale <= 0.0) throw std::runtime_error("fish_atd: norm_scale must be > 0");
  }
};

// ---- Model configuration ---------------------------------------------------
struct TurnDecodeDefaults {
  double theta = 0.6;
  double theta_ev = 0.2;
  int tol = 2;
  int k_confirm = 2;
  int max_silent_chunks = 6;
  int confirm_extra_chunks = 1;
  int soft_reset_chunks = 906;
  int hard_reset_chunks = 2000;
  int reset_quiet_chunks = 6;
};

struct FishAtdConfig {
  int vocab_size = 252288;
  int hidden = 2560;
  int n_layers = 32;
  int q_heads = 16;
  int kv_heads = 4;
  int head_dim = 256;
  int inter = 9216;
  double rms_eps = 1e-6;
  double rope_theta = 1e7;
  int rope_dim = 64;  // head_dim * partial_rotary_factor(0.25)
  int full_attn_interval = 4;
  int gdn_key_heads = 16;
  int gdn_key_dim = 128;
  int gdn_value_heads = 32;
  int gdn_value_dim = 128;
  int conv_kernel = 4;

  int enc_d_model = 1280;
  int enc_layers = 32;
  int enc_heads = 20;
  int enc_ffn = 5120;
  int enc_down = 480;
  int enc_out = 2560;
  double enc_norm_eps = 1e-5;

  int chunk_frames = 300;
  int chunk_encoder_lo = 35;
  int chunk_encoder_hi = 39;
  int tokens_per_chunk = 8;
  int audio_slots = 4;
  int preroll_chunks_default = 4;
  int max_chunks = 2000;

  std::vector<int> turn_ids;
  std::vector<std::string> turn_names;
  int playing_id = 252235;
  int idle_id = 252236;
  int turn_slot_id = 252237;
  int audio_start_id = 248070;
  int audio_end_id = 248071;
  int audio_pad_id = 248076;
  int audio_feat_len = 39;  // get_feat_extract_output_lengths(300)

  TurnDecodeDefaults decode;
  MelCalibration mel;

  static FishAtdConfig load(const std::string& dir) {
    FishAtdConfig c;
    Json root = JsonParser::parse_file(dir + "/config.json");

    const Json& tc = root.at("text_config");
    c.vocab_size = tc.at("vocab_size").as_int();
    c.hidden = tc.at("hidden_size").as_int();
    c.n_layers = tc.at("num_hidden_layers").as_int();
    c.q_heads = tc.at("num_attention_heads").as_int();
    c.kv_heads = tc.at("num_key_value_heads").as_int();
    c.head_dim = tc.at("head_dim").as_int();
    c.inter = tc.at("intermediate_size").as_int();
    c.rms_eps = tc.at("rms_norm_eps").as_num();
    c.full_attn_interval = tc.at("full_attention_interval").as_int();
    c.gdn_key_heads = tc.at("linear_num_key_heads").as_int();
    c.gdn_key_dim = tc.at("linear_key_head_dim").as_int();
    c.gdn_value_heads = tc.at("linear_num_value_heads").as_int();
    c.gdn_value_dim = tc.at("linear_value_head_dim").as_int();
    c.conv_kernel = tc.at("linear_conv_kernel_dim").as_int();
    const Json& rp = tc.at("rope_parameters");
    c.rope_theta = rp.at("rope_theta").as_num();
    double factor = rp.at("partial_rotary_factor").as_num();
    c.rope_dim = static_cast<int>(c.head_dim * factor);

    const Json& ac = root.at("audio_encoder_config");
    c.enc_d_model = ac.at("d_model").as_int();
    c.enc_layers = ac.at("encoder_layers").as_int();
    c.enc_heads = ac.at("encoder_attention_heads").as_int();
    c.enc_ffn = ac.at("encoder_ffn_dim").as_int();
    c.enc_down = ac.at("downsample_hidden_size").as_int();
    c.enc_out = ac.at("output_dim").as_int();
    c.chunk_frames = ac.at("chunk_frames").as_int();
    const Json& cf = ac.at("chunk_encoder_frames");
    c.chunk_encoder_lo = cf.arr[0].as_int();
    c.chunk_encoder_hi = cf.arr[1].as_int();

    const Json& td = root.at("turn_detection");
    c.tokens_per_chunk = td.at("tokens_per_chunk").as_int();
    c.audio_slots = td.at("audio_slots_per_chunk").as_int();
    c.preroll_chunks_default = td.at("preroll_chunks").as_int();
    c.max_chunks = td.at("max_chunks").as_int();
    for (const Json& v : td.at("turn_token_ids").arr) c.turn_ids.push_back(v.as_int());
    for (const Json& v : td.at("turn_token_names").arr) c.turn_names.push_back(v.as_str());
    c.playing_id = td.at("state_token_ids").at("playing").as_int();
    c.idle_id = td.at("state_token_ids").at("idle").as_int();
    c.turn_slot_id = td.at("turn_slot_token_id").as_int();
    c.audio_start_id = td.at("audio_start_token_id").as_int();
    c.audio_end_id = td.at("audio_end_token_id").as_int();
    c.audio_pad_id = td.at("audio_pad_token_id").as_int();

    const Json& dd = td.at("decode_defaults");
    c.decode.theta = dd.at("theta").as_num();
    c.decode.theta_ev = dd.at("theta_ev").as_num();
    c.decode.tol = dd.at("tol").as_int();
    c.decode.k_confirm = dd.at("k_confirm").as_int();
    c.decode.max_silent_chunks = dd.at("max_silent_chunks").as_int();
    c.decode.confirm_extra_chunks = dd.at("confirm_extra_chunks").as_int();
    c.decode.soft_reset_chunks = dd.at("soft_reset_chunks").as_int();
    c.decode.hard_reset_chunks = dd.at("hard_reset_chunks").as_int();
    c.decode.reset_quiet_chunks = dd.at("reset_quiet_chunks").as_int();

    if (const Json* mc = td.find("mel_calibration")) c.mel = MelCalibration::from_json(*mc);
    else c.mel = MelCalibration{};

    // mel_calibration.json is authoritative when present.
    std::ifstream mf(dir + "/mel_calibration.json");
    if (mf) {
      std::ostringstream ss;
      ss << mf.rdbuf();
      c.mel = MelCalibration::from_json(JsonParser::parse(ss.str()));
    }
    c.validate();
    return c;
  }

  void validate() {
    if (n_layers != 32 || hidden != 2560)
      throw std::runtime_error("fish_atd: only the shipped Realtime1-Mini-ATD shape is supported");
    if (q_heads * head_dim != 4096 || kv_heads * head_dim != 1024)
      throw std::runtime_error("fish_atd: bad attention geometry");
    if (gdn_key_heads * gdn_key_dim != 2048 || gdn_value_heads * gdn_value_dim != 4096)
      throw std::runtime_error("fish_atd: bad GDN geometry");
    if (enc_d_model != enc_heads * 64 || enc_layers != 32)
      throw std::runtime_error("fish_atd: bad audio encoder geometry");
    if (turn_ids.size() != 8 || turn_names.size() != 8)
      throw std::runtime_error("fish_atd: expected 8 turn tokens");
    if (chunk_encoder_hi - chunk_encoder_lo != audio_slots)
      throw std::runtime_error("fish_atd: encoder slice must yield audio_slots");
    audio_feat_len = feat_extract_len(chunk_frames);
    if (audio_feat_len != 39)
      throw std::runtime_error("fish_atd: expected 39 post-CNN frames for 300 mel frames");
  }

  // Mirrors get_feat_extract_output_lengths for a single length. Python //
  // is floor division, which matters when leave == 0 (numerator -1).
  static int floor_div2(int a) {
    int q = a / 2;
    int r = a % 2;
    if (r < 0) --q;
    return q;
  }
  static int feat_extract_len(int input_lengths) {
    int leave = input_lengths % 100;
    int feat_lengths = floor_div2(leave - 1) + 1;
    int once = floor_div2(feat_lengths - 1) + 1;
    int twice = floor_div2(once - 1) + 1;
    return twice + (input_lengths / 100) * 13;
  }
};

}  // namespace fish_atd
