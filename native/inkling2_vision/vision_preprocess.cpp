// SPDX-License-Identifier: Apache-2.0
#include "vision_preprocess.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace umminfer::inkling2_vision {

namespace {

// Minimal, strict, self-contained JSON value & parser for config.json and
// safetensors headers so native/inkling2_vision has zero external dependencies.
struct JsonVal {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  int64_t inum = 0;
  bool is_int = false;
  std::string str;
  std::vector<JsonVal> arr;
  std::unordered_map<std::string, JsonVal> obj;

  bool has(const std::string& k) const {
    return type == Type::Object && obj.count(k) != 0;
  }
  const JsonVal& at(const std::string& k) const {
    auto it = obj.find(k);
    if (it == obj.end()) {
      throw std::invalid_argument("JSON missing key: " + k);
    }
    return it->second;
  }
};

class JsonParser {
 public:
  JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

  JsonVal parse() {
    skip_ws();
    JsonVal v = parse_value();
    skip_ws();
    return v;
  }

 private:
  const char* p_;
  const char* end_;

  void skip_ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) {
      ++p_;
    }
  }

  char peek() const {
    if (p_ >= end_) throw std::invalid_argument("unexpected end of JSON");
    return *p_;
  }

  void expect(char c) {
    if (peek() != c) {
      throw std::invalid_argument(std::string("JSON expected '") + c + "'");
    }
    ++p_;
  }

  JsonVal parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') {
      JsonVal v;
      v.type = JsonVal::Type::String;
      v.str = parse_string();
      return v;
    }
    if (c == 't') {
      consume_literal("true");
      JsonVal v;
      v.type = JsonVal::Type::Bool;
      v.b = true;
      return v;
    }
    if (c == 'f') {
      consume_literal("false");
      JsonVal v;
      v.type = JsonVal::Type::Bool;
      v.b = false;
      return v;
    }
    if (c == 'n') {
      consume_literal("null");
      return JsonVal{};
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    throw std::invalid_argument(std::string("unexpected JSON char: ") + c);
  }

  void consume_literal(const char* lit) {
    while (*lit) {
      if (p_ >= end_ || *p_ != *lit) {
        throw std::invalid_argument("invalid JSON literal");
      }
      ++p_;
      ++lit;
    }
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (p_ < end_) {
      char c = *p_++;
      if (c == '"') return out;
      if (c == '\\') {
        if (p_ >= end_) throw std::invalid_argument("unterminated escape");
        char e = *p_++;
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
            if (p_ + 4 > end_) throw std::invalid_argument("bad \\u escape");
            unsigned code = 0;
            for (int i = 0; i < 4; ++i) {
              char h = *p_++;
              code <<= 4;
              if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
              else throw std::invalid_argument("bad hex in \\u escape");
            }
            if (code < 0x80) {
              out.push_back(static_cast<char>(code));
            } else if (code < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (code >> 6)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (code >> 12)));
              out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default:
            out.push_back(e);
            break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::invalid_argument("unterminated JSON string");
  }

  JsonVal parse_number() {
    const char* start = p_;
    bool is_float = false;
    if (*p_ == '-') ++p_;
    while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
    if (p_ < end_ && *p_ == '.') {
      is_float = true;
      ++p_;
      while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
    }
    if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
      is_float = true;
      ++p_;
      if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
      while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
    }
    std::string token(start, p_);
    JsonVal v;
    v.type = JsonVal::Type::Number;
    v.num = std::strtod(token.c_str(), nullptr);
    v.is_int = !is_float;
    if (!is_float) {
      v.inum = std::strtoll(token.c_str(), nullptr, 10);
    } else {
      v.inum = static_cast<int64_t>(v.num);
    }
    return v;
  }

  JsonVal parse_array() {
    expect('[');
    JsonVal v;
    v.type = JsonVal::Type::Array;
    skip_ws();
    if (peek() == ']') {
      ++p_;
      return v;
    }
    while (true) {
      v.arr.push_back(parse_value());
      skip_ws();
      char c = peek();
      if (c == ']') {
        ++p_;
        return v;
      }
      expect(',');
    }
  }

  JsonVal parse_object() {
    expect('{');
    JsonVal v;
    v.type = JsonVal::Type::Object;
    skip_ws();
    if (peek() == '}') {
      ++p_;
      return v;
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      expect(':');
      JsonVal val = parse_value();
      v.obj.emplace(std::move(key), std::move(val));
      skip_ws();
      char c = peek();
      if (c == '}') {
        ++p_;
        return v;
      }
      expect(',');
    }
  }
};

uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (8 * i);
  }
  return v;
}

}  // namespace

VisionConfig load_vision_config_from_json(const std::string& config_json_path) {
  std::ifstream ifs(config_json_path);
  if (!ifs) {
    throw std::invalid_argument("cannot open config json: " + config_json_path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string content = oss.str();

  JsonParser parser(content.data(), content.size());
  const JsonVal root = parser.parse();

  VisionConfig cfg;
  if (root.has("image_token_id")) {
    cfg.image_token_id = static_cast<int>(root.at("image_token_id").inum);
  }
  const JsonVal& vc = root.has("vision_config") ? root.at("vision_config") : root;
  if (vc.type != JsonVal::Type::Object) {
    throw std::invalid_argument("vision_config is not a JSON object");
  }

  auto get_int = [&](const char* k, int def) -> int {
    return vc.has(k) ? static_cast<int>(vc.at(k).inum) : def;
  };
  auto get_float = [&](const char* k, float def) -> float {
    return vc.has(k) ? static_cast<float>(vc.at(k).num) : def;
  };

  cfg.hidden_size = get_int("hidden_size", cfg.hidden_size);
  cfg.num_hidden_layers = get_int("num_hidden_layers", cfg.num_hidden_layers);
  cfg.num_attention_heads =
      get_int("num_attention_heads", cfg.num_attention_heads);
  cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
  cfg.num_channels = get_int("num_channels", cfg.num_channels);
  if (vc.has("patch_size")) {
    cfg.patch_size = static_cast<int>(vc.at("patch_size").inum);
  } else if (vc.has("native_patch_size")) {
    cfg.patch_size = static_cast<int>(vc.at("native_patch_size").inum);
  }
  if (vc.has("spatial_merge_size")) {
    cfg.spatial_merge_size = static_cast<int>(vc.at("spatial_merge_size").inum);
  } else if (vc.has("adapter_merge_size")) {
    cfg.spatial_merge_size = static_cast<int>(vc.at("adapter_merge_size").inum);
  }
  cfg.temporal_patch_size =
      get_int("temporal_patch_size", cfg.temporal_patch_size);
  cfg.posemb_grid_size = get_int("posemb_grid_size", cfg.posemb_grid_size);
  cfg.projection_hidden_dim =
      get_int("projection_hidden_dim", cfg.projection_hidden_dim);
  if (vc.has("projector_bias")) {
    cfg.projector_bias = vc.at("projector_bias").b;
  }
  cfg.text_hidden_size = get_int("text_hidden_size", cfg.text_hidden_size);
  cfg.layer_norm_eps = get_float("layer_norm_eps", cfg.layer_norm_eps);

  if (vc.has("intermediate_size")) {
    cfg.intermediate_size = static_cast<int>(vc.at("intermediate_size").inum);
  } else if (vc.has("mlp_ratio")) {
    cfg.intermediate_size =
        static_cast<int>(std::lround(cfg.hidden_size * vc.at("mlp_ratio").num));
  } else {
    cfg.intermediate_size = cfg.hidden_size * 4;
  }

  if (vc.has("rope_parameters") &&
      vc.at("rope_parameters").type == JsonVal::Type::Object &&
      vc.at("rope_parameters").has("rope_theta")) {
    cfg.rope_theta =
        static_cast<float>(vc.at("rope_parameters").at("rope_theta").num);
  }
  return cfg;
}

ImageGridTHW compute_image_grid_thw(int height, int width,
                                    const VisionConfig& cfg) {
  if (height <= 0 || width <= 0) {
    throw std::invalid_argument("image height and width must be positive");
  }
  const int tile = cfg.tile_size();
  ImageGridTHW g;
  g.t = 1;
  g.h = (height + tile - 1) / tile;
  g.w = (width + tile - 1) / tile;
  return g;
}

void rgba_to_rgb_checkerboard(const uint8_t* rgba_hwc, int height, int width,
                              std::vector<uint8_t>& out_rgb_hwc) {
  if (height <= 0 || width <= 0 || rgba_hwc == nullptr) {
    throw std::invalid_argument("invalid RGBA image arguments");
  }
  out_rgb_hwc.resize(static_cast<size_t>(height) * width * 3);
  for (int y = 0; y < height; ++y) {
    const int row_blk = y / 8;
    for (int x = 0; x < width; ++x) {
      const int col_blk = x / 8;
      const int bg = ((row_blk + col_blk) % 2 == 0) ? 204 : 153;
      const size_t src_idx = (static_cast<size_t>(y) * width + x) * 4;
      const size_t dst_idx = (static_cast<size_t>(y) * width + x) * 3;
      const int a = rgba_hwc[src_idx + 3];
      const int inv_a = 255 - a;
      for (int c = 0; c < 3; ++c) {
        const int v = (static_cast<int>(rgba_hwc[src_idx + c]) * a +
                       bg * inv_a + 127) /
                      255;
        out_rgb_hwc[dst_idx + c] = static_cast<uint8_t>(v);
      }
    }
  }
}

void pixel_values_to_flat_patches(const float* pixel_values,
                                  const ImageGridTHW& grid_thw,
                                  const VisionConfig& cfg,
                                  std::vector<float>& out_flat_patches) {
  const int merge = cfg.spatial_merge_size;
  const int patch = cfg.patch_size;
  const int tile = cfg.tile_size();
  const int C = cfg.num_channels;
  const int num_tokens = grid_thw.num_merged_tokens();
  const int num_patches = num_tokens * merge * merge;
  const int pdim = patch * patch * C;

  out_flat_patches.resize(static_cast<size_t>(num_patches) * pdim);

  // pixel_values layout: [tok, merge_r(in_row)*patch + py, merge_c(in_col)*patch + px, c]
  // target flat_patches layout:
  //   [(tok * merge + in_row) * merge + in_col, (py * patch + px) * C + c]
  for (int tok = 0; tok < num_tokens; ++tok) {
    const float* tile_ptr =
        pixel_values + static_cast<size_t>(tok) * tile * tile * C;
    for (int ir = 0; ir < merge; ++ir) {
      for (int ic = 0; ic < merge; ++ic) {
        const int p_idx = (tok * merge + ir) * merge + ic;
        float* dst = out_flat_patches.data() + static_cast<size_t>(p_idx) * pdim;
        for (int py = 0; py < patch; ++py) {
          const int ty = ir * patch + py;
          const float* src_row =
              tile_ptr + (static_cast<size_t>(ty) * tile + ic * patch) * C;
          float* dst_row = dst + static_cast<size_t>(py) * patch * C;
          std::memcpy(dst_row, src_row,
                      static_cast<size_t>(patch) * C * sizeof(float));
        }
      }
    }
  }
}

PreprocessedImage preprocess_rgb_to_patches(const uint8_t* rgb_hwc, int height,
                                            int width,
                                            const VisionConfig& cfg) {
  if (rgb_hwc == nullptr) {
    throw std::invalid_argument("rgb_hwc must not be null");
  }
  PreprocessedImage out;
  out.grid_thw = compute_image_grid_thw(height, width, cfg);
  const int rows = out.grid_thw.h;
  const int cols = out.grid_thw.w;
  const int tile = cfg.tile_size();
  const int C = cfg.num_channels;
  const int num_tokens = out.grid_thw.num_merged_tokens();

  out.pixel_values.resize(static_cast<size_t>(num_tokens) * tile * tile * C);

  float norm_pad[3];
  for (int c = 0; c < C; ++c) {
    norm_pad[c] =
        (cfg.pad_value_raw * cfg.rescale_factor - cfg.image_mean[c]) /
        cfg.image_std[c];
  }

  for (int br = 0; br < rows; ++br) {
    for (int bc = 0; bc < cols; ++bc) {
      const int tok = br * cols + bc;
      float* dst_tile =
          out.pixel_values.data() + static_cast<size_t>(tok) * tile * tile * C;
      for (int dy = 0; dy < tile; ++dy) {
        const int y = br * tile + dy;
        for (int dx = 0; dx < tile; ++dx) {
          const int x = bc * tile + dx;
          float* dst = dst_tile + (static_cast<size_t>(dy) * tile + dx) * C;
          if (y < height && x < width) {
            const uint8_t* src =
                rgb_hwc + (static_cast<size_t>(y) * width + x) * C;
            for (int c = 0; c < C; ++c) {
              dst[c] = (static_cast<float>(src[c]) * cfg.rescale_factor -
                        cfg.image_mean[c]) /
                       cfg.image_std[c];
            }
          } else {
            for (int c = 0; c < C; ++c) {
              dst[c] = norm_pad[c];
            }
          }
        }
      }
    }
  }

  pixel_values_to_flat_patches(out.pixel_values.data(), out.grid_thw, cfg,
                               out.flat_patches);
  return out;
}

PosembBilinearTaps compute_posemb_bilinear_taps(const ImageGridTHW& grid_thw,
                                                const VisionConfig& cfg) {
  const int merge = cfg.spatial_merge_size;
  const int side = cfg.posemb_grid_size;
  const int H_p = grid_thw.patch_grid_h(merge);
  const int W_p = grid_thw.patch_grid_w(merge);
  const int num_patches = grid_thw.num_native_patches(merge);
  const int blocks_w = grid_thw.w;

  PosembBilinearTaps out;
  out.num_patches = num_patches;
  out.indices.resize(static_cast<size_t>(num_patches) * 4);
  out.weights.resize(static_cast<size_t>(num_patches) * 4);

  auto axis_taps = [side](int idx, int size, int taps[2], float wts[2]) {
    const float src =
        (static_cast<float>(idx) + 0.5f) * static_cast<float>(side) /
            static_cast<float>(size) -
        0.5f;
    const float fl = std::floor(src);
    const int f_int = static_cast<int>(fl);
    for (int k = 0; k < 2; ++k) {
      const int raw = f_int + k;
      taps[k] = std::max(0, std::min(side - 1, raw));
      const float dist = std::fabs(src - (fl + static_cast<float>(k)));
      wts[k] = std::max(0.0f, 1.0f - dist);
    }
  };

  for (int p = 0; p < num_patches; ++p) {
    const int within = p % (H_p * W_p);
    const int in_col = within % merge;
    const int in_row = (within / merge) % merge;
    const int block_col = (within / (merge * merge)) % blocks_w;
    const int block_row = within / (merge * merge * blocks_w);
    const int row = block_row * merge + in_row;
    const int col = block_col * merge + in_col;

    int ht[2], wt[2];
    float hw[2], ww[2];
    axis_taps(row, H_p, ht, hw);
    axis_taps(col, W_p, wt, ww);

    const size_t base = static_cast<size_t>(p) * 4;
    out.indices[base + 0] = ht[0] * side + wt[0];
    out.indices[base + 1] = ht[0] * side + wt[1];
    out.indices[base + 2] = ht[1] * side + wt[0];
    out.indices[base + 3] = ht[1] * side + wt[1];

    out.weights[base + 0] = hw[0] * ww[0];
    out.weights[base + 1] = hw[0] * ww[1];
    out.weights[base + 2] = hw[1] * ww[0];
    out.weights[base + 3] = hw[1] * ww[1];
  }

  return out;
}

AxialRopeTable compute_axial_rope_cos_sin(const ImageGridTHW& grid_thw,
                                          const VisionConfig& cfg) {
  const int merge = cfg.spatial_merge_size;
  const int num_patches = grid_thw.num_native_patches(merge);
  const int seq_len = num_patches + 1;  // CLS at 0, patches at 1..num_patches
  const int spatial_dim = cfg.head_dim / 2;     // 32
  const int half_pairs = spatial_dim / 2;       // 16
  const int num_pairs = cfg.head_dim / 2;       // 32
  const int H_p = grid_thw.patch_grid_h(merge);
  const int W_p = grid_thw.patch_grid_w(merge);
  const int blocks_w = grid_thw.w;

  std::vector<float> inv_freq(half_pairs);
  for (int k = 0; k < half_pairs; ++k) {
    const double exp_val =
        static_cast<double>(2 * k) / static_cast<double>(spatial_dim);
    inv_freq[k] = static_cast<float>(
        1.0 / std::pow(static_cast<double>(cfg.rope_theta), exp_val));
  }

  AxialRopeTable out;
  out.seq_len = seq_len;
  out.num_pairs = num_pairs;
  out.cos_table.resize(static_cast<size_t>(seq_len) * num_pairs);
  out.sin_table.resize(static_cast<size_t>(seq_len) * num_pairs);

  for (int s = 0; s < seq_len; ++s) {
    float pos_h = 0.0f;
    float pos_w = 0.0f;
    if (s > 0) {
      const int p = s - 1;
      const int within = p % (H_p * W_p);
      const int in_col = within % merge;
      const int in_row = (within / merge) % merge;
      const int block_col = (within / (merge * merge)) % blocks_w;
      const int block_row = within / (merge * merge * blocks_w);
      pos_h = static_cast<float>(block_row * merge + in_row + 1);
      pos_w = static_cast<float>(block_col * merge + in_col + 1);
    }

    float* c_dst = out.cos_table.data() + static_cast<size_t>(s) * num_pairs;
    float* s_dst = out.sin_table.data() + static_cast<size_t>(s) * num_pairs;
    // Order: freq_w first [0..half_pairs), then freq_h [half_pairs..num_pairs)
    for (int k = 0; k < half_pairs; ++k) {
      const float aw = pos_w * inv_freq[k];
      c_dst[k] = std::cos(aw);
      s_dst[k] = std::sin(aw);

      const float ah = pos_h * inv_freq[k];
      c_dst[half_pairs + k] = std::cos(ah);
      s_dst[half_pairs + k] = std::sin(ah);
    }
  }

  return out;
}

size_t SafetensorsReader::dtype_bytes(const std::string& dtype) {
  if (dtype == "BF16" || dtype == "F16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  if (dtype == "U8" || dtype == "I8" || dtype == "BOOL" ||
      dtype == "F8_E4M3" || dtype == "F8_E5M2") {
    return 1;
  }
  throw std::invalid_argument("unsupported safetensors dtype: " + dtype);
}

SafetensorsReader::SafetensorsReader(const std::string& path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    throw std::invalid_argument("cannot open safetensors: " + path);
  }
  struct stat st {};
  if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
    ::close(fd_);
    fd_ = -1;
    throw std::invalid_argument("invalid safetensors file: " + path);
  }
  mapping_size_ = static_cast<size_t>(st.st_size);
  mapping_ = ::mmap(nullptr, mapping_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (mapping_ == MAP_FAILED) {
    mapping_ = nullptr;
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("mmap failed for " + path);
  }

  const auto* base = static_cast<const uint8_t*>(mapping_);
  const uint64_t header_len = read_u64_le(base);
  data_region_ = 8 + static_cast<size_t>(header_len);
  if (data_region_ > mapping_size_) {
    ::munmap(mapping_, mapping_size_);
    mapping_ = nullptr;
    ::close(fd_);
    fd_ = -1;
    throw std::invalid_argument("bad safetensors header length in " + path);
  }

  JsonParser parser(reinterpret_cast<const char*>(base + 8),
                    static_cast<size_t>(header_len));
  const JsonVal hdr = parser.parse();
  if (hdr.type != JsonVal::Type::Object) {
    throw std::invalid_argument("safetensors header is not a JSON object");
  }

  for (const auto& kv : hdr.obj) {
    if (kv.first == "__metadata__") continue;
    const JsonVal& e = kv.second;
    SafetensorInfo info;
    info.dtype = e.at("dtype").str;
    for (const auto& d : e.at("shape").arr) {
      info.shape.push_back(static_cast<size_t>(d.inum));
    }
    const auto& offs = e.at("data_offsets").arr;
    if (offs.size() != 2) {
      throw std::invalid_argument("bad data_offsets for " + kv.first);
    }
    info.byte_offset = static_cast<size_t>(offs[0].inum);
    const size_t end_off = static_cast<size_t>(offs[1].inum);
    info.byte_size = end_off - info.byte_offset;
    tensors_.emplace(kv.first, std::move(info));
  }
}

SafetensorsReader::~SafetensorsReader() {
  if (mapping_ != nullptr) ::munmap(mapping_, mapping_size_);
  if (fd_ >= 0) ::close(fd_);
}

const SafetensorInfo& SafetensorsReader::info(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::invalid_argument("missing safetensors key: " + name);
  }
  return it->second;
}

const void* SafetensorsReader::data_ptr(const SafetensorInfo& t) const {
  return static_cast<const uint8_t*>(mapping_) + data_region_ + t.byte_offset;
}

}  // namespace umminfer::inkling2_vision
