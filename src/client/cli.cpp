// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"

#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "http.hpp"
#include "voice.hpp"
#include "umminfer/client/client.hpp"

namespace umminfer::client {
namespace {

struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Options {
 public:
  Options(int argc, char** argv, int start, std::set<std::string> values,
          std::set<std::string> booleans, std::set<std::string> repeated = {})
      : values_allowed_(std::move(values)),
        booleans_allowed_(std::move(booleans)),
        repeated_(std::move(repeated)) {
    for (int i = start; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--help") {
        help = true;
        continue;
      }
      if (arg.rfind("--", 0) != 0) throw UsageError("unexpected argument: " + arg);
      std::string key = arg.substr(2);
      std::string value;
      if (const size_t eq = key.find('='); eq != std::string::npos) {
        value = key.substr(eq + 1);
        key.resize(eq);
        if (!values_allowed_.count(key) && !repeated_.count(key)) {
          throw UsageError("unknown option: --" + key);
        }
      } else if (booleans_allowed_.count(key)) {
        if (!repeated_.count(key) && flags_.count(key)) {
          throw UsageError("duplicate option: --" + key);
        }
        flags_.emplace(key, "true");
        continue;
      } else if (values_allowed_.count(key) || repeated_.count(key)) {
        if (++i >= argc) throw UsageError("--" + key + " needs a value");
        value = argv[i];
      } else {
        throw UsageError("unknown option: --" + key);
      }
      if (!repeated_.count(key) && flags_.count(key)) {
        throw UsageError("duplicate option: --" + key);
      }
      flags_.emplace(key, value);
    }
  }

  bool has(const std::string& key) const { return flags_.count(key) != 0; }
  std::string get(const std::string& key, const std::string& fallback = {}) const {
    const auto it = flags_.find(key);
    return it == flags_.end() ? fallback : it->second;
  }
  std::vector<std::string> all(const std::string& key) const {
    std::vector<std::string> out;
    const auto range = flags_.equal_range(key);
    for (auto it = range.first; it != range.second; ++it) out.push_back(it->second);
    return out;
  }

  bool help = false;

 private:
  std::set<std::string> values_allowed_;
  std::set<std::string> booleans_allowed_;
  std::set<std::string> repeated_;
  std::multimap<std::string, std::string> flags_;
};

void usage(const std::string& command, std::ostream& out) {
  if (command == "chat") {
    out << "usage: umm-infer chat --prompt TEXT [--url https://api.openai.com/v1] "
           "[--model M] [--system TEXT] [--stream] [--native-allocator-telemetry] "
           "[--behavior-logprobs] [--max-tokens N] [--temperature X] "
           "[--top-p X] [--seed N] [--timeout-ms N] [--first-token-ms N] [--stall-ms N] "
           "[--max-attempts N]\n"
           "       [--image-url URL ... | --video-input PATH] [--video-url URL ...]\n"
           "       [--audio PATH]  --video-input accepts .mp4/.webm/.mov up to 32 MiB\n"
           "       [--video-frame-policy uniform|temporal [--video-motion-threshold X]\n"
           "        [--video-scene-threshold X] [--video-frame-budget 4|8|16]]\n"
           "                                      native video input selection\n"
           "       [--audio-out PATH --voice NAME [--ref-audio PATH]]  speech output\n"
           "       [--image-out PATH [--image-prompt TEXT] [--image-size WxH]\n"
           "        [--image-steps N] [--image-ref PATH] [--image-seed N]\n"
           "        [--image-format png|jpeg]]  generated/edited image\n"
           "       [--video-out PATH [--video-prompt TEXT] [--video-size WxH]\n"
           "        [--video-seconds N] [--video-fps N] [--video-frames N]\n"
           "        [--video-steps N] [--video-guidance X] [--video-teacache-thresh X]\n"
           "        [--video-seed N] [--video-image PATH]]  generated video\n"
           "       [--narrative [--narrative-visual-mode auto|image|video]\n"
           "        [--narrative-no-allow-text-only]\n"
           "        [--narrative-continuity off|prompt_anchor|i2v_chain]\n"
           "        [--narrative-style-anchor TEXT] [--video-teacache-thresh X]]\n";
  } else if (command == "speech") {
    out << "usage: umm-infer speech --url URL --model M --text TEXT --out PATH "
           "[--voice NAME] [--format wav|pcm] [--ref-audio PATH] [--timeout-ms N]\n";
  } else if (command == "render") {
    out << "usage: umm-infer render --url URL --kind image|video --prompt TEXT --out PATH\n"
           "           [--size WxH] [--steps N] [--frames N] [--fps N] [--seconds N]\n"
           "           [--guidance F] [--seed N] [--teacache-thresh F] [--image PATH]\n"
           "           [--timeout-ms N] [--max-attempts N]\n";
  } else if (command == "transcribe") {
    out << "usage: umm-infer transcribe --url http://127.0.0.1:8000 --model M --file PATH "
           "[--format wav|pcm] [--language L] [--prompt TEXT] [--max-new-tokens N] "
           "[--timeout-ms N] [--stall-ms N]\n";
  } else if (command == "realtime") {
    out << "usage: umm-infer realtime --url http://127.0.0.1:8000 --model M --file PATH "
           "[--format wav|pcm] [--language L] [--prompt TEXT] [--live-result] "
           "[--chunk-ms N] [--final-timeout-ms N] [--final-url URL] [--stall-ms N] "
           "[--ping-interval-ms N]\n";
  } else if (command == "voice") {
    out << "usage: umm-infer voice --url http://127.0.0.1:8000 --model M "
           "[--voice NAME] [--silence-ms N] [--max-new-tokens N]\n"
           "       [--no-echo-suppression] [--connect-timeout-ms N] "
           "[--reconnect-attempts N] [--reconnect-delay-ms N]\n"
           "       [--input-device ALSA_NAME] [--output-device ALSA_NAME]\n"
           "       --no-echo-suppression disables server-side echo suppression (default: on).\n"
           "       Type 'echo on'/'echo off' (or '/echo on'/'/echo off') to toggle echo "
           "suppression live, or 'stop' (or EOF) to Stop Voice.\n";
  } else if (command == "image") {
    out << "usage: umm-infer image generate --url URL --model M --prompt TEXT --out PATH\n"
           "           [--n N] [--size WxH] [--field NAME=VALUE ...] [--timeout-ms N]\n"
           "       umm-infer image edit --url URL --model M --prompt TEXT --out PATH\n"
           "           --image PATH [--image PATH ...] [--field NAME=VALUE ...]\n"
           "           [--timeout-ms N]\n"
           "       image parts are sent in command-line order. A field value that is\n"
           "       valid JSON is sent as JSON, otherwise as a string.\n";
  } else if (command == "video") {
    out << "usage: umm-infer video create --url URL --model M --prompt TEXT\n"
           "           [--field NAME=VALUE ...] [--timeout-ms N]\n"
           "       umm-infer video status --url URL --id ID [--timeout-ms N]\n"
           "       umm-infer video content --url URL --id ID --out PATH [--variant N]\n"
           "           [--timeout-ms N]  --variant selects a zero-based output index\n"
           "       umm-infer video delete --url URL --id ID [--timeout-ms N]\n";
  }
}

int64_t integer(const Options& options, const std::string& key, int64_t fallback,
                int64_t minimum, int64_t maximum) {
  if (!options.has(key)) return fallback;
  const std::string text = options.get(key);
  int64_t value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value < minimum ||
      value > maximum) {
    throw UsageError("invalid --" + key + ": " + text);
  }
  return value;
}

double number(const Options& options, const std::string& key, double fallback,
              double minimum, double maximum) {
  if (!options.has(key)) return fallback;
  const std::string text = options.get(key);
  // "--temperature=" must not fall through as 0.0.
  if (text.empty()) throw UsageError("--" + key + " needs a value");
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (end != text.c_str() + text.size() || !std::isfinite(value) || value < minimum ||
      value > maximum) {
    throw UsageError("invalid --" + key + ": " + text);
  }
  return value;
}

Milliseconds milliseconds(const Options& options, const std::string& key, int64_t fallback) {
  return Milliseconds{integer(options, key, fallback, 0, 86400000)};
}

std::string environment(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "";
}

std::string api_key_from_environment() {
  std::string key = environment("UMMINFER_API_KEY");
  if (key.empty()) key = environment("OPENAI_API_KEY");
  return key;
}

std::string read_stream(std::istream& input) {
  std::string out;
  char buffer[16384];
  while (input) {
    input.read(buffer, sizeof(buffer));
    const auto count = input.gcount();
    if (count > 0 && static_cast<size_t>(count) > (1u << 30) -
          std::min<size_t>(out.size(), 1u << 30)) {
      throw Error(ErrorCode::kBadRequest, "input exceeds 1 GiB");
    }
    out.append(buffer, static_cast<size_t>(count));
  }
  return out;
}

std::string read_file(const std::string& path) {
  if (path.empty()) throw UsageError("--file is required");
  if (path == "-") return read_stream(std::cin);
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error || size > 1u << 30) throw Error(ErrorCode::kBadRequest, "audio file is missing or too large");
  std::ifstream input(path, std::ios::binary);
  if (!input) throw Error(ErrorCode::kBadRequest, "cannot open audio file");
  std::string out(size, '\0');
  if (size > 0) input.read(out.data(), static_cast<std::streamsize>(size));
  if (!input) throw Error(ErrorCode::kBadRequest, "cannot read complete audio file");
  return out;
}

std::string read_limited(const std::string& path, size_t limit, const char* label) {
  if (path.empty()) throw UsageError(std::string("--") + label + " path is required");
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error || size > limit) {
    throw Error(ErrorCode::kBadRequest, std::string(label) + " is missing or too large");
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) throw Error(ErrorCode::kBadRequest, std::string("cannot open ") + label);
  std::string out(size, '\0');
  if (size > 0) input.read(out.data(), static_cast<std::streamsize>(size));
  if (!input) throw Error(ErrorCode::kBadRequest, std::string("cannot read complete ") + label);
  return out;
}

// Every output target is checked before the request is sent. A billable
// generation must not be discarded because the local path is unusable.
void check_output(const std::string& path) {
  std::error_code status;
  if (std::filesystem::exists(path, status)) {
    throw Error(ErrorCode::kBadRequest, "output file already exists: " + path);
  }
  if (status) {
    throw Error(ErrorCode::kBadRequest, "cannot inspect output path: " + status.message());
  }
}

// The first artifact uses --out unchanged. Each later one inserts -<index>
// before the extension, so the set is deterministic for a given command line.
std::vector<std::string> artifact_paths(const std::string& out, size_t count) {
  const size_t slash = out.find_last_of('/');
  const size_t dot = out.find_last_of('.');
  const bool has_extension = dot != std::string::npos &&
                             (slash == std::string::npos || dot > slash) && dot + 1 < out.size();
  const std::string stem = has_extension ? out.substr(0, dot) : out;
  const std::string extension = has_extension ? out.substr(dot) : std::string{};
  std::vector<std::string> paths;
  paths.reserve(count);
  for (size_t index = 0; index < count; ++index) {
    if (index == 0) {
      paths.push_back(out);
    } else {
      paths.push_back(stem + "-" + std::to_string(index + 1) + extension);
    }
  }
  return paths;
}

// Outputs go through PartWriter: the final path appears atomically and an
// existing file is never replaced. All parts are written first and published
// after, so a write failure leaves no artifact behind. A publish failure
// removes the ones this call already published.
void write_outputs(const std::vector<std::string>& paths,
                   const std::vector<std::string>& blobs) {
  if (paths.size() != blobs.size()) {
    throw Error(ErrorCode::kBadRequest, "output count does not match the result");
  }
  std::set<std::string> unique(paths.begin(), paths.end());
  if (unique.size() != paths.size()) {
    throw Error(ErrorCode::kBadRequest, "output paths collide");
  }
  for (const auto& path : paths) check_output(path);
  std::vector<std::unique_ptr<detail::PartWriter>> writers;
  try {
    for (const auto& path : paths) {
      writers.push_back(std::make_unique<detail::PartWriter>(path));
    }
    for (size_t index = 0; index < paths.size(); ++index) {
      writers[index]->write(blobs[index]);
    }
  } catch (const std::exception& error) {
    throw Error(ErrorCode::kBadRequest, std::string("cannot write output: ") + error.what());
  }
  std::vector<std::string> published;
  try {
    for (size_t index = 0; index < paths.size(); ++index) {
      writers[index]->publish();
      published.push_back(paths[index]);
    }
  } catch (const std::exception& error) {
    std::error_code ignored;
    for (const auto& path : published) std::filesystem::remove(path, ignored);
    throw Error(ErrorCode::kBadRequest, std::string("cannot publish output: ") + error.what());
  }
  for (const auto& path : paths) std::cout << path << '\n';
}

void write_output(const std::string& path, std::string_view bytes) {
  if (path.empty()) throw UsageError("--out is required");
  check_output(path);
  try {
    detail::PartWriter writer(path);
    writer.write(bytes);
    writer.publish();
  } catch (const std::exception& error) {
    throw Error(ErrorCode::kBadRequest, std::string("cannot write output: ") + error.what());
  }
}

std::string audio_pcm(const Options& options) {
  std::string bytes = read_file(options.get("file"));
  std::string format = options.get("format");
  if (format.empty()) {
    format = options.get("file").size() >= 4 &&
                     options.get("file").substr(options.get("file").size() - 4) == ".wav"
                 ? "wav"
                 : "pcm";
  }
  if (format == "wav") return pcm16_from_wav(bytes);
  if (format != "pcm") throw UsageError("--format must be wav or pcm");
  if (bytes.size() % 2 != 0) throw Error(ErrorCode::kBadRequest, "PCM16 audio has an odd byte count");
  return bytes;
}

std::string extension_of(const std::string& path) {
  const size_t dot = path.find_last_of('.');
  if (dot == std::string::npos) return {};
  std::string out = path.substr(dot + 1);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string basename_of(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string image_content_type(const std::string& path) {
  const std::string extension = extension_of(path);
  if (extension == "png") return "image/png";
  if (extension == "jpg" || extension == "jpeg") return "image/jpeg";
  if (extension == "webp") return "image/webp";
  return "application/octet-stream";
}

std::string video_content_type(const std::string& path) {
  const std::string extension = extension_of(path);
  if (extension == "mp4") return "video/mp4";
  if (extension == "webm") return "video/webm";
  if (extension == "mov") return "video/quicktime";
  throw UsageError("--video-input must be a .mp4, .webm, or .mov file");
}

std::string input_audio_format(const std::string& path) {
  const std::string extension = extension_of(path);
  if (extension == "wav" || extension == "mp3") return extension;
  throw UsageError("--audio must be a .wav or .mp3 file");
}

nlohmann::json field_value(const std::string& text) {
  const nlohmann::json parsed = nlohmann::json::parse(text, nullptr, false);
  // A valid JSON value is sent with its decoded meaning. That includes a quoted
  // string: --field task="t2va" is the string t2va, not the source text.
  if (!parsed.is_discarded()) return parsed;
  return nlohmann::json(text);
}

void add_fields(const Options& options, nlohmann::json& body) {
  for (const auto& field : options.all("field")) {
    const size_t eq = field.find('=');
    if (eq == std::string::npos || eq == 0) {
      throw UsageError("--field requires NAME=VALUE: " + field);
    }
    body[field.substr(0, eq)] = field_value(field.substr(eq + 1));
  }
}

OpenAIConfig media_config(const Options& options) {
  OpenAIConfig config;
  const std::string url = options.get("url", environment("OPENAI_BASE_URL"));
  if (url.empty()) {
    throw UsageError("--url is required: pass the ummInfer serve address");
  }
  config.base_url = url;
  config.model = options.get("model", environment("OPENAI_MODEL"));
  config.api_key = api_key_from_environment();
  config.timeout = milliseconds(options, "timeout-ms", 600000);
  return config;
}

void require_model(const OpenAIConfig& config) {
  if (config.model.empty()) throw UsageError("--model is required");
}

const Artifact* find_artifact(const ChatResponse& response,
                              std::string_view media_type) {
  for (const auto& artifact : response.artifacts) {
    if (artifact.media_type == media_type) return &artifact;
  }
  return nullptr;
}

std::optional<uint64_t> non_negative_integer(const nlohmann::json& value) {
  if (value.is_boolean() || !value.is_number_integer()) return std::nullopt;
  if (value.is_number_unsigned()) return value.get<uint64_t>();
  const int64_t signed_value = value.get<int64_t>();
  if (signed_value < 0) return std::nullopt;
  return static_cast<uint64_t>(signed_value);
}

std::string format_telemetry_bytes(uint64_t bytes) {
  constexpr double kKiB = 1024.0;
  constexpr double kMiB = 1024.0 * 1024.0;
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  char buffer[64];
  const double value = static_cast<double>(bytes);
  if (value >= kGiB) {
    std::snprintf(buffer, sizeof(buffer), "%.1f GiB", value / kGiB);
    return buffer;
  }
  if (value >= kMiB) {
    std::snprintf(buffer, sizeof(buffer), "%.1f MiB", value / kMiB);
    return buffer;
  }
  if (value >= kKiB) {
    std::snprintf(buffer, sizeof(buffer), "%.1f KiB", value / kKiB);
    return buffer;
  }
  return std::to_string(bytes) + " B";
}

void print_native_allocator_telemetry(const nlohmann::json& telemetry,
                                      std::ostream& err) {
  if (!telemetry.is_object()) return;
  const auto stages_it = telemetry.find("stages");
  if (stages_it == telemetry.end() || !stages_it->is_array()) return;

  size_t covered = 0;
  const size_t total = stages_it->size();
  std::optional<uint64_t> max_peak;
  std::vector<std::string> reasons;
  std::set<std::string> seen_reasons;

  for (const auto& stage : *stages_it) {
    if (!stage.is_object()) continue;
    const auto cov_it = stage.find("coverage");
    const bool is_covered =
        cov_it != stage.end() && cov_it->is_string() &&
        cov_it->get<std::string>() == "COVERED";
    std::optional<uint64_t> peak;
    if (is_covered) {
      const auto peak_it = stage.find("allocated_bytes_peak");
      if (peak_it != stage.end()) peak = non_negative_integer(*peak_it);
    }
    if (is_covered && peak.has_value()) {
      ++covered;
      max_peak = max_peak ? std::max(*max_peak, *peak) : *peak;
    } else {
      const auto reason_it = stage.find("reason");
      if (reason_it != stage.end() && reason_it->is_string()) {
        const std::string reason = reason_it->get<std::string>();
        if (!reason.empty() && seen_reasons.insert(reason).second) {
          reasons.push_back(reason);
        }
      }
    }
  }

  if (covered > 0 && max_peak.has_value()) {
    err << "[telemetry] VRAM: " << format_telemetry_bytes(*max_peak)
        << " peak (covered=" << covered << "/" << total << ")\n";
    return;
  }
  err << "[telemetry] VRAM: N/C";
  if (!reasons.empty()) {
    err << " (";
    for (size_t i = 0; i < reasons.size(); ++i) {
      if (i > 0) err << ", ";
      err << reasons[i];
    }
    err << ")";
  }
  err << '\n';
}

void print_behavior_evidence(const ChatResponse& response, std::ostream& err) {
  const std::string header = response.behavior_evidence_header.empty()
                                 ? "absent"
                                 : response.behavior_evidence_header;
  err << "[behavior] x-umminfer-behavior-evidence: " << header;
  if (response.behavior_evidence && response.behavior_evidence->is_object()) {
    const auto& evidence = *response.behavior_evidence;
    err << " (payload=present";
    if (const auto it = evidence.find("format");
        it != evidence.end() && it->is_string()) {
      err << ", format=" << it->get<std::string>();
    }
    if (const auto it = evidence.find("token_ids");
        it != evidence.end() && it->is_array()) {
      err << ", tokens=" << it->size();
    }
    if (const auto it = evidence.find("mask");
        it != evidence.end() && it->is_array()) {
      size_t supervised = 0;
      for (const auto& bit : *it) {
        if (!bit.is_boolean() && bit.is_number_integer() &&
            bit.get<int64_t>() == 1) {
          ++supervised;
        }
      }
      err << ", supervised=" << supervised;
    }
    if (const auto it = evidence.find("tokenizer_sha256");
        it != evidence.end() && it->is_string()) {
      const std::string& sha = it->get<std::string>();
      err << ", tokenizer_sha256="
          << sha.substr(0, std::min<size_t>(12, sha.size()));
    }
    err << ")\n";
  } else {
    err << " (payload=none)\n";
  }
}

int chat(int argc, char** argv, std::atomic<bool>* cancel) {
  Options options(argc, argv, 2,
                  {"url", "model", "prompt", "system", "max-tokens", "temperature",
                   "top-p", "seed", "timeout-ms", "first-token-ms", "stall-ms",
                   "max-attempts", "audio", "audio-out", "voice", "ref-audio",
                   "video-input", "video-frame-policy", "video-motion-threshold",
                   "video-scene-threshold", "video-frame-budget",
                   "image-out", "image-prompt", "image-size", "image-steps",
                   "image-ref", "image-seed", "image-format", "video-out",
                   "video-prompt", "video-size", "video-seconds", "video-fps",
                   "video-frames", "video-steps", "video-guidance",
                   "video-teacache-thresh", "video-seed", "video-image",
                   "narrative-visual-mode", "narrative-continuity",
                   "narrative-style-anchor"},
                  {"stream", "native-allocator-telemetry", "behavior-logprobs",
                   "narrative", "narrative-no-allow-text-only"},
                  {"image-url", "video-url"});
  if (options.help) {
    usage("chat", std::cout);
    return 0;
  }
  OpenAIConfig config;
  config.base_url = options.get("url", environment("OPENAI_BASE_URL").empty()
                                               ? config.base_url
                                               : environment("OPENAI_BASE_URL"));
  config.model = options.get("model", environment("OPENAI_MODEL").empty()
                                            ? "gpt-4.1-mini"
                                            : environment("OPENAI_MODEL"));
  config.api_key = api_key_from_environment();
  config.timeout = milliseconds(options, "timeout-ms", config.timeout.count());
  config.max_attempts = static_cast<int>(integer(options, "max-attempts", 3, 1, 10));
  OpenAIClient client(config);
  ChatRequest request;
  std::string prompt = options.get("prompt");
  if (!options.has("prompt")) prompt = read_stream(std::cin);
  if (options.has("system")) request.messages.push_back({"system", options.get("system"), {}});

  const std::vector<std::string> image_urls = options.all("image-url");
  const std::vector<std::string> video_urls = options.all("video-url");
  const bool video_input = options.has("video-input");
  std::optional<VideoFrameSelection> frame_selection;
  const bool has_frame_policy = options.has("video-frame-policy");
  const bool has_frame_budget = options.has("video-frame-budget");
  const bool has_motion_threshold = options.has("video-motion-threshold");
  const bool has_scene_threshold = options.has("video-scene-threshold");
  if ((has_frame_policy || has_frame_budget || has_motion_threshold || has_scene_threshold) &&
      !video_input && video_urls.empty()) {
    throw UsageError("video frame selection requires --video-input or --video-url");
  }
  if (has_frame_policy) {
    frame_selection.emplace();
    frame_selection->policy = options.get("video-frame-policy");
    if (frame_selection->policy != "uniform" && frame_selection->policy != "temporal") {
      throw UsageError("--video-frame-policy must be uniform or temporal");
    }
  }
  if (has_frame_budget) {
    if (!frame_selection) frame_selection.emplace();
    const int64_t budget = integer(options, "video-frame-budget", 8, 4, 16);
    if (budget != 4 && budget != 8 && budget != 16) {
      throw UsageError("--video-frame-budget must be exactly 4, 8, or 16");
    }
    frame_selection->max_frames = static_cast<int>(budget);
  }
  if (has_motion_threshold || has_scene_threshold) {
    if (!frame_selection || frame_selection->policy != "temporal") {
      throw UsageError("video thresholds require --video-frame-policy temporal");
    }
    if (has_motion_threshold) {
      frame_selection->motion_threshold =
          number(options, "video-motion-threshold", 0, 0, 1);
    }
    if (has_scene_threshold) {
      frame_selection->scene_threshold =
          number(options, "video-scene-threshold", 0, 0, 1);
    }
  }
  if (video_input && !image_urls.empty()) {
    throw UsageError("--video-input and --image-url are mutually exclusive");
  }
  if (video_input && !video_urls.empty()) {
    throw UsageError("--video-input and --video-url are mutually exclusive");
  }
  const bool input_audio = options.has("audio");
  if (image_urls.empty() && video_urls.empty() && !video_input && !input_audio) {
    request.messages.push_back({"user", std::move(prompt), {}});
  } else {
    Message message;
    message.role = "user";
    if (!prompt.empty()) {
      ContentPart part;
      part.kind = ContentPart::Kind::kText;
      part.text = std::move(prompt);
      message.parts.push_back(std::move(part));
    }
    for (const auto& url : image_urls) {
      ContentPart part;
      part.kind = ContentPart::Kind::kImageUrl;
      part.url = url;
      message.parts.push_back(std::move(part));
    }
    for (const auto& url : video_urls) {
      ContentPart part;
      part.kind = ContentPart::Kind::kVideoUrl;
      part.url = url;
      part.frame_selection = frame_selection;
      message.parts.push_back(std::move(part));
    }
    if (video_input) {
      const std::string path = options.get("video-input");
      const std::string bytes = read_limited(path, 32u << 20, "video-input");
      if (bytes.empty()) throw Error(ErrorCode::kBadRequest, "video-input is empty");
      ContentPart part;
      part.kind = ContentPart::Kind::kVideoUrl;
      part.url = "data:" + video_content_type(path) + ";base64," +
                 detail::base64_encode(bytes);
      part.frame_selection = frame_selection;
      message.parts.push_back(std::move(part));
    }
    if (input_audio) {
      const std::string path = options.get("audio");
      ContentPart part;
      part.kind = ContentPart::Kind::kInputAudio;
      part.audio_format = input_audio_format(path);
      part.audio = detail::base64_encode(read_limited(path, 32u << 20, "audio"));
      message.parts.push_back(std::move(part));
    }
    request.messages.push_back(std::move(message));
  }

  request.max_tokens = static_cast<int>(integer(options, "max-tokens", 0, 0, 1000000));
  if (options.has("temperature")) request.temperature = number(options, "temperature", 0, 0, 2);
  if (options.has("top-p")) request.top_p = number(options, "top-p", 0, 0, 1);
  if (options.has("seed")) {
    request.seed = integer(options, "seed", 0, std::numeric_limits<int64_t>::min(),
                           std::numeric_limits<int64_t>::max());
  }
  request.first_token_timeout = milliseconds(options, "first-token-ms", 0);
  request.stall_timeout = milliseconds(options, "stall-ms", 0);
  request.stream = options.has("stream");
  request.native_allocator_telemetry = options.has("native-allocator-telemetry");
  request.behavior_logprobs = options.has("behavior-logprobs");
  request.cancel = cancel;

  auto add_modality = [&](const char* mod) {
    if (request.modalities.empty()) request.modalities.push_back("text");
    if (std::find(request.modalities.begin(), request.modalities.end(), mod) ==
        request.modalities.end()) {
      request.modalities.push_back(mod);
    }
  };

  const std::string audio_out = options.get("audio-out");
  if (options.has("audio-out") && audio_out.empty()) {
    throw UsageError("--audio-out requires a path");
  }
  if (!audio_out.empty()) {
    AudioOutput output;
    output.voice = options.get("voice");
    if (output.voice.empty()) throw UsageError("--audio-out requires --voice");
    if (options.has("ref-audio")) {
      const std::string ref_bytes =
          read_limited(options.get("ref-audio"), 16u << 20, "ref-audio");
      output.ref_audio = detail::base64_encode(ref_bytes);
    }
    // Checked before the request: the speech is billable and local failure must
    // not discard it.
    check_output(audio_out);
    add_modality("audio");
    request.audio = std::move(output);
  } else if (options.has("voice") || options.has("ref-audio")) {
    throw UsageError("--voice and --ref-audio require --audio-out");
  }

  const std::string image_out = options.get("image-out");
  if (options.has("image-out") && image_out.empty()) {
    throw UsageError("--image-out requires a path");
  }
  if (!image_out.empty()) {
    ImageOutput output;
    output.prompt = options.get("image-prompt");
    if (options.has("image-size")) output.size = options.get("image-size");
    if (options.has("image-steps")) {
      output.steps = integer(options, "image-steps", 0, 1, 100);
    }
    if (options.has("image-ref")) {
      const std::string ref_path = options.get("image-ref");
      const std::string mime = image_content_type(ref_path);
      if (mime.rfind("image/", 0) != 0) {
        throw UsageError("--image-ref must be a .png, .jpg, .jpeg, or .webp file");
      }
      const std::string bytes = read_limited(ref_path, 16u << 20, "image-ref");
      output.image = "data:" + mime + ";base64," + detail::base64_encode(bytes);
    }
    if (options.has("image-seed")) {
      output.seed = integer(options, "image-seed", 0, 0,
                            std::numeric_limits<int64_t>::max());
    }
    if (options.has("image-format")) output.output_format = options.get("image-format");
    if (output.output_format != "png" && output.output_format != "jpeg") {
      throw UsageError("--image-format must be png or jpeg");
    }
    check_output(image_out);
    add_modality("image");
    request.image = std::move(output);
  } else if (options.has("image-prompt") || options.has("image-size") ||
             options.has("image-steps") || options.has("image-ref") ||
             options.has("image-seed") || options.has("image-format")) {
    throw UsageError("image options require --image-out");
  }

  const std::string video_out = options.get("video-out");
  if (options.has("video-out") && video_out.empty()) {
    throw UsageError("--video-out requires a path");
  }
  if (!video_out.empty()) {
    VideoOutput output;
    output.prompt = options.get("video-prompt");
    if (options.has("video-size")) output.size = options.get("video-size");
    if (options.has("video-seconds")) {
      output.seconds = integer(options, "video-seconds", 0, 1, 600);
    }
    if (options.has("video-fps")) {
      output.fps = integer(options, "video-fps", 0, 1, 120);
    }
    if (options.has("video-frames")) {
      output.num_frames = integer(options, "video-frames", 0, 1, 241);
    }
    if (options.has("video-steps")) {
      output.steps = integer(options, "video-steps", 0, 1, 100);
    }
    if (options.has("video-guidance")) {
      output.guidance_scale = number(options, "video-guidance", 0, 0, 30);
    }
    if (options.has("video-teacache-thresh")) {
      output.teacache_thresh =
          number(options, "video-teacache-thresh", 0.0, 0.0, 0.25);
    }
    if (options.has("video-seed")) {
      output.seed = integer(options, "video-seed", 0, 0,
                            std::numeric_limits<int64_t>::max());
    }
    if (options.has("video-image")) {
      const std::string ref_path = options.get("video-image");
      const std::string mime = image_content_type(ref_path);
      if (mime.rfind("image/", 0) != 0) {
        throw UsageError("--video-image must be a .png, .jpg, .jpeg, or .webp file");
      }
      const std::string bytes = read_limited(ref_path, 16u << 20, "video-image");
      output.image = "data:" + mime + ";base64," + detail::base64_encode(bytes);
    }
    check_output(video_out);
    add_modality("video");
    request.video = std::move(output);
  } else if (options.has("video-prompt") || options.has("video-size") ||
             options.has("video-seconds") || options.has("video-fps") ||
             options.has("video-frames") || options.has("video-steps") ||
             options.has("video-guidance") || options.has("video-seed") ||
             options.has("video-image")) {
    throw UsageError("video options require --video-out");
  }

  const bool has_narrative_suboption =
      options.has("narrative-visual-mode") ||
      options.has("narrative-no-allow-text-only") ||
      options.has("narrative-continuity") ||
      options.has("narrative-style-anchor");
  if (!options.has("narrative") && has_narrative_suboption) {
    throw UsageError("narrative options require --narrative");
  }
  if (options.has("narrative")) {
    NarrativeOptions narrative;
    narrative.enabled = true;
    narrative.allow_text_only = !options.has("narrative-no-allow-text-only");
    if (options.has("narrative-visual-mode")) {
      const std::string mode = options.get("narrative-visual-mode");
      if (mode != "auto" && mode != "image" && mode != "video") {
        throw UsageError("--narrative-visual-mode must be auto, image, or video");
      }
      narrative.visual_mode = mode;
    }
    if (options.has("narrative-continuity")) {
      const std::string cmode = options.get("narrative-continuity");
      if (cmode != "off" && cmode != "prompt_anchor" && cmode != "i2v_chain") {
        throw UsageError(
            "--narrative-continuity must be off, prompt_anchor, or i2v_chain");
      }
      narrative.continuity_mode = cmode;
    }
    if (options.has("narrative-style-anchor")) {
      const std::string raw = options.get("narrative-style-anchor");
      const size_t first = raw.find_first_not_of(" \t\r\n");
      if (first == std::string::npos) {
        throw UsageError("--narrative-style-anchor must not be empty");
      }
      const size_t last = raw.find_last_not_of(" \t\r\n");
      const std::string trimmed = raw.substr(first, last - first + 1);
      if (trimmed.size() > 256) {
        throw UsageError(
            "--narrative-style-anchor must be at most 256 UTF-8 bytes");
      }
      narrative.style_anchor = trimmed;
    }
    const std::string effective_mode = narrative.visual_mode.value_or("auto");
    if (effective_mode != "video") add_modality("image");
    if (effective_mode != "image") add_modality("video");
    request.stream = true;
    request.narrative = std::move(narrative);
  }
  if (video_out.empty() && options.has("video-teacache-thresh")) {
    if (!request.narrative || !request.narrative->enabled) {
      throw UsageError(
          "--video-teacache-thresh requires --video-out or --narrative");
    }
    if (request.narrative->visual_mode.value_or("auto") == "image") {
      throw UsageError(
          "--video-teacache-thresh cannot be used with --narrative-visual-mode "
          "image without --video-out");
    }
    VideoOutput output;
    output.teacache_thresh =
        number(options, "video-teacache-thresh", 0.0, 0.0, 0.25);
    request.video = std::move(output);
  }

  if (request.stream) {
    request.on_delta = [](const std::string& delta) {
      std::cout << delta << std::flush;
    };
  }
  const ChatResponse response = client.chat(request);
  if (!request.stream) std::cout << response.text;
  std::cout << '\n';
  if (!audio_out.empty()) {
    // The unified TTS leg delivers audio as an artifact; the fixed upstream
    // proxy still uses the legacy delta audio field.
    const Artifact* audio_artifact = find_artifact(response, "audio");
    const std::string& audio_bytes =
        audio_artifact != nullptr ? audio_artifact->data : response.audio;
    if (audio_bytes.empty()) {
      throw Error(ErrorCode::kEmpty, "the server returned no audio");
    }
    write_output(audio_out, audio_bytes);
    if (!response.audio_transcript.empty()) {
      std::cerr << "transcript: " << response.audio_transcript << '\n';
    }
  }
  if (!image_out.empty()) {
    const Artifact* image_artifact = find_artifact(response, "image");
    if (image_artifact == nullptr) {
      throw Error(ErrorCode::kEmpty, "the server returned no image");
    }
    write_output(image_out, image_artifact->data);
  }
  if (!video_out.empty()) {
    const Artifact* video_artifact = find_artifact(response, "video");
    if (video_artifact == nullptr) {
      throw Error(ErrorCode::kEmpty, "the server returned no video");
    }
    write_output(video_out, video_artifact->data);
  }
  if (request.native_allocator_telemetry && response.telemetry) {
    print_native_allocator_telemetry(*response.telemetry, std::cerr);
  }
  if (request.behavior_logprobs) {
    print_behavior_evidence(response, std::cerr);
  }
  return 0;
}

int speech(int argc, char** argv, std::atomic<bool>* cancel) {
  Options options(argc, argv, 2,
                  {"url", "model", "text", "out", "voice", "format", "ref-audio",
                   "timeout-ms"},
                  {});
  if (options.help) {
    usage("speech", std::cout);
    return 0;
  }
  const std::string text = options.get("text");
  if (text.empty()) throw UsageError("--text is required");
  const std::string out = options.get("out");
  if (out.empty()) throw UsageError("--out is required");
  const std::string format = options.get("format", "wav");
  if (format != "wav" && format != "pcm") {
    throw UsageError("--format must be wav or pcm");
  }
  check_output(out);

  const OpenAIConfig config = media_config(options);
  require_model(config);
  OpenAIClient client(config);

  SpeechRequest request;
  request.model = config.model;
  request.input = text;
  request.voice = options.get("voice", "vivian");
  request.response_format = format;
  if (options.has("ref-audio")) {
    const std::string ref_bytes =
        read_limited(options.get("ref-audio"), 16u << 20, "ref-audio");
    request.ref_audio = detail::base64_encode(ref_bytes);
  }
  request.timeout = milliseconds(options, "timeout-ms", 0);
  request.cancel = cancel;
  write_output(out, client.speech(request));
  std::cout << out << '\n';
  return 0;
}

int render(int argc, char** argv, std::atomic<bool>* cancel) {
  Options options(argc, argv, 2,
                  {"url", "kind", "prompt", "out", "size", "steps", "frames",
                   "fps", "seconds", "guidance", "seed", "teacache-thresh",
                   "image", "timeout-ms", "max-attempts"},
                  {});
  if (options.help) {
    usage("render", std::cout);
    return 0;
  }
  const std::string kind = options.get("kind");
  if (kind.empty()) throw UsageError("--kind is required");
  if (kind != "image" && kind != "video") {
    throw UsageError("--kind must be image or video");
  }
  const std::string prompt = options.get("prompt");
  if (prompt.empty()) throw UsageError("--prompt is required");
  const std::string out = options.get("out");
  if (out.empty()) throw UsageError("--out is required");

  const bool is_image = kind == "image";
  if (is_image && (options.has("frames") || options.has("fps") ||
                   options.has("seconds") || options.has("guidance") ||
                   options.has("teacache-thresh"))) {
    throw UsageError(
        "--frames, --fps, --seconds, --guidance, and --teacache-thresh are "
        "only valid with --kind video");
  }

  VisualRenderRequest request;
  request.kind = kind;
  request.prompt = prompt;
  if (options.has("size")) {
    const std::string size = options.get("size");
    if (size.empty()) throw UsageError("--size must be non-empty");
    request.size = size;
  }
  if (options.has("steps")) {
    request.steps = integer(options, "steps", 0, 1, 100);
  }
  if (options.has("seed")) {
    request.seed = integer(options, "seed", 0,
                           std::numeric_limits<int64_t>::min(),
                           std::numeric_limits<int64_t>::max());
  }
  if (!is_image) {
    if (options.has("frames")) {
      request.num_frames =
          integer(options, "frames", 0, 1, std::numeric_limits<int64_t>::max());
    }
    if (options.has("fps")) {
      request.fps =
          integer(options, "fps", 0, 1, std::numeric_limits<int64_t>::max());
    }
    if (options.has("seconds")) {
      request.seconds = integer(options, "seconds", 0, 1,
                                std::numeric_limits<int64_t>::max());
    }
    if (options.has("guidance")) {
      request.guidance_scale =
          number(options, "guidance", 0.0, 0.0, std::numeric_limits<double>::max());
    }
    if (options.has("teacache-thresh")) {
      request.teacache_thresh =
          number(options, "teacache-thresh", 0.0, 0.0, 0.25);
    }
  }
  if (options.has("image")) {
    const std::string ref_path = options.get("image");
    const std::string mime = image_content_type(ref_path);
    if (mime.rfind("image/", 0) != 0) {
      throw UsageError("--image must be a .png, .jpg, .jpeg, or .webp file");
    }
    const std::string bytes = read_limited(ref_path, 16u << 20, "image");
    if (bytes.empty()) throw Error(ErrorCode::kBadRequest, "image is empty");
    request.image = "data:" + mime + ";base64," + detail::base64_encode(bytes);
  }

  OpenAIConfig config = media_config(options);
  config.max_attempts = static_cast<int>(integer(options, "max-attempts", 1, 1, 10));
  check_output(out);

  OpenAIClient client(config);
  request.timeout = milliseconds(options, "timeout-ms", 0);
  request.cancel = cancel;
  const VisualRenderResponse response = client.visual_render(request);
  write_output(out, response.bytes);
  std::cout << out << '\n';
  return 0;
}

ASRConfig asr_config(const Options& options) {
  ASRConfig config;
  config.base_url = options.get("url", "http://127.0.0.1:8000");
  config.model = options.get("model");
  config.final_base_url = options.get("final-url");
  config.api_key = api_key_from_environment();
  config.stall_timeout = milliseconds(options, "stall-ms", config.stall_timeout.count());
  return config;
}

int transcribe(int argc, char** argv, std::atomic<bool>* cancel) {
  Options options(argc, argv, 2,
                  {"url", "model", "file", "format", "language", "prompt", "audio-layout",
                   "max-new-tokens", "timeout-ms", "stall-ms"},
                  {});
  if (options.help) {
    usage("transcribe", std::cout);
    return 0;
  }
  ASRClient client(asr_config(options));
  TranscribeRequest request;
  request.pcm = audio_pcm(options);
  request.language = options.get("language");
  request.prompt = options.get("prompt");
  request.audio_layout = options.get("audio-layout");
  request.max_new_tokens = static_cast<int>(integer(options, "max-new-tokens", 0, 0, 1000000));
  request.timeout = milliseconds(options, "timeout-ms", 0);
  request.cancel = cancel;
  std::cout << client.transcribe(request).text << '\n';
  return 0;
}

int realtime(int argc, char** argv, std::atomic<bool>* cancel) {
  Options options(argc, argv, 2,
                  {"url", "final-url", "model", "file", "format", "language", "prompt", "audio-layout",
                   "max-new-tokens", "chunk-ms", "final-timeout-ms", "stall-ms",
                   "ping-interval-ms"},
                  {"live-result"});
  if (options.help) {
    usage("realtime", std::cout);
    return 0;
  }
  ASRClient client(asr_config(options));
  RealtimeRequest request;
  request.language = options.get("language");
  request.prompt = options.get("prompt");
  request.audio_layout = options.get("audio-layout");
  request.max_new_tokens = static_cast<int>(integer(options, "max-new-tokens", 0, 0, 1000000));
  request.live_result = options.has("live-result");
  request.final_timeout = milliseconds(options, "final-timeout-ms", request.final_timeout.count());
  request.ping_interval = milliseconds(options, "ping-interval-ms", 0);
  request.cancel = cancel;
  request.on_partial = [](const std::string& text) {
    std::cerr << "partial: " << text << '\n';
  };
  const int64_t chunk_ms = integer(options, "chunk-ms", 100, 20, 5000);
  const size_t chunk_bytes = static_cast<size_t>(chunk_ms * 32);
  const std::string pcm = audio_pcm(options);
  auto session = client.realtime(request);
  // Sleep in 50 ms steps so SIGINT is honoured inside a long chunk interval.
  // ponytail: fixed step, raise it to a waitable event if jitter matters.
  const auto pause = [&](int64_t total_ms) {
    constexpr int64_t kStep = 50;
    for (int64_t slept = 0; slept < total_ms; slept += kStep) {
      if (cancel->load()) return;
      std::this_thread::sleep_for(Milliseconds{std::min(kStep, total_ms - slept)});
    }
  };
  for (size_t offset = 0; offset < pcm.size() && !cancel->load();) {
    const size_t count = std::min(chunk_bytes, pcm.size() - offset);
    session->send(std::string_view(pcm).substr(offset, count));
    offset += count;
    if (offset < pcm.size()) pause(chunk_ms);
  }
  if (cancel->load()) throw Error(ErrorCode::kCancelled, "request cancelled");
  const TranscribeResponse response = session->finish();
  if (request.ping_interval.count() > 0) {
    const auto stats = session->ping_stats();
    std::cerr << "realtime ping sent=" << stats.sent << " pong=" << stats.pongs
              << '\n';
  }
  std::cout << response.text << '\n';
  return 0;
}

std::string normalize_voice_command(std::string text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = text.find_last_not_of(" \t\r\n");
  text = text.substr(first, last - first + 1);
  std::string normalized;
  normalized.reserve(text.size());
  bool in_space = false;
  for (unsigned char c : text) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      if (!in_space) {
        normalized.push_back(' ');
        in_space = true;
      }
    } else {
      normalized.push_back(static_cast<char>(std::tolower(c)));
      in_space = false;
    }
  }
  return normalized;
}

bool voice_stop_command(const std::string& text) {
  const std::string normalized = normalize_voice_command(text);
  return normalized == "stop" || normalized == "stop voice" || normalized == "/stop" ||
         normalized == "/stop-voice" || normalized == "quit" || normalized == "exit" ||
         normalized == "/quit";
}

std::optional<bool> voice_echo_command(const std::string& text) {
  const std::string normalized = normalize_voice_command(text);
  if (normalized == "echo on" || normalized == "/echo on") return true;
  if (normalized == "echo off" || normalized == "/echo off") return false;
  return std::nullopt;
}

int voice(int argc, char** argv, std::atomic<bool>* cancel) {
  Options options(argc, argv, 2,
                  {"url", "model", "voice", "silence-ms", "max-new-tokens",
                   "connect-timeout-ms", "reconnect-attempts", "reconnect-delay-ms",
                   "input-device", "output-device"},
                  {"no-echo-suppression"});
  if (options.help) {
    usage("voice", std::cout);
    return 0;
  }
  detail::VoiceConfig config;
  config.base_url = options.get("url", "http://127.0.0.1:8000");
  config.model = options.get("model", environment("OPENAI_MODEL"));
  config.api_key = api_key_from_environment();
  config.voice = options.get("voice", "vivian");
  config.input_device = options.get("input-device");
  config.output_device = options.get("output-device");
  config.silence_ms = static_cast<int>(integer(options, "silence-ms", 400, 100, 5000));
  config.echo_suppression = !options.has("no-echo-suppression");
  config.max_new_tokens =
      static_cast<int>(integer(options, "max-new-tokens", 256, 1, 1000000));
  config.connect_timeout = milliseconds(options, "connect-timeout-ms", 10000);
  config.reconnect_attempts =
      static_cast<int>(integer(options, "reconnect-attempts", 2, 0, 10));
  config.reconnect_delay = milliseconds(options, "reconnect-delay-ms", 250);
  config.cancel = cancel;
  if (config.model.empty()) throw UsageError("--model is required");

  std::mutex output_mu;
  bool response_has_output = false;
  detail::VoiceHandlers handlers;
  handlers.on_status = [&](const std::string& text) {
    std::lock_guard lock(output_mu);
    std::cerr << "[voice] " << text << '\n';
  };
  handlers.on_error = [&](const std::string& text) {
    std::lock_guard lock(output_mu);
    std::cerr << "[voice] error: " << text << '\n';
  };
  handlers.on_partial = [&](const std::string& text) {
    std::lock_guard lock(output_mu);
    std::cerr << "[voice] partial: " << text << '\n';
  };
  handlers.on_transcript = [&](const std::string& text) {
    std::lock_guard lock(output_mu);
    if (response_has_output) {
      std::cout << '\n';
      response_has_output = false;
    }
    std::cout << "you: " << text << '\n' << std::flush;
  };
  handlers.on_response_text = [&](const std::string& text) {
    std::lock_guard lock(output_mu);
    if (!text.empty()) response_has_output = true;
    std::cout << text << std::flush;
  };
  handlers.on_response_completed = [&](const std::string&) {
    std::lock_guard lock(output_mu);
    response_has_output = false;
    std::cout << '\n' << std::flush;
  };
  handlers.on_response_cancelled = [&](const detail::VoiceBargeInCutPoint& cut_point) {
    std::lock_guard lock(output_mu);
    if (response_has_output) {
      std::cout << '\n' << std::flush;
      response_has_output = false;
    }
    std::cerr << "[voice] " << cut_point.label << '\n';
  };

  detail::VoiceClient client(config, std::move(handlers));
  std::atomic<bool> control_stop{false};
  std::thread control([&] {
    std::string pending;
    char buffer[1024];
    while (!control_stop.load(std::memory_order_relaxed)) {
      pollfd input{STDIN_FILENO, POLLIN | POLLHUP | POLLERR, 0};
      const int ready = ::poll(&input, 1, 50);
      if (ready < 0) {
        if (errno == EINTR) continue;
        break;
      }
      if (ready == 0) continue;
      const ssize_t count = ::read(STDIN_FILENO, buffer, sizeof(buffer));
      if (count < 0) {
        if (errno == EINTR || errno == EAGAIN) continue;
        break;
      }
      if (count == 0) {
        client.request_stop();
        return;
      }
      pending.append(buffer, static_cast<size_t>(count));
      if (pending.size() > 4096) {
        std::lock_guard lock(output_mu);
        std::cerr << "[voice] control input is too long; enter 'echo on', 'echo off', or 'stop' "
                     "to end voice\n";
        pending.clear();
        continue;
      }
      size_t newline = std::string::npos;
      while ((newline = pending.find('\n')) != std::string::npos) {
        const std::string line = pending.substr(0, newline);
        pending.erase(0, newline + 1);
        if (voice_stop_command(line)) {
          client.request_stop();
          return;
        }
        if (const auto echo_enabled = voice_echo_command(line); echo_enabled.has_value()) {
          client.set_echo_suppression(*echo_enabled);
          continue;
        }
        if (!normalize_voice_command(line).empty()) {
          std::lock_guard lock(output_mu);
          std::cerr << "[voice] enter 'echo on', 'echo off', or 'stop' to Stop Voice; "
                       "microphone input stays live\n";
        }
      }
    }
  });

  std::exception_ptr failure;
  try {
    client.run();
  } catch (...) {
    failure = std::current_exception();
  }
  control_stop = true;
  client.request_stop();
  if (control.joinable()) control.join();
  if (failure) std::rethrow_exception(failure);
  const uint64_t barge_ins = client.barge_in_count();
  if (barge_ins > 0) {
    std::cerr << "[voice] Voice stopped (barge_ins=" << barge_ins << ")\n";
  } else {
    std::cerr << "[voice] Voice stopped\n";
  }
  return 0;
}

int image(int argc, char** argv, std::atomic<bool>* cancel) {
  std::string subcommand = argc >= 3 ? argv[2] : "";
  if (subcommand == "--help" || subcommand == "-h") {
    usage("image", std::cout);
    return 0;
  }
  if (subcommand != "generate" && subcommand != "edit") {
    std::cerr << "error: image requires the subcommand generate or edit\n";
    usage("image", std::cerr);
    return 2;
  }
  const bool generate = subcommand == "generate";
  Options options(argc, argv, 3,
                  {"url", "model", "prompt", "out", "n", "size", "timeout-ms"},
                  {}, generate ? std::set<std::string>{"field"}
                               : std::set<std::string>{"image", "field"});
  if (options.help) {
    usage("image", std::cout);
    return 0;
  }
  // Every required argument and every output target is checked before a
  // request is sent. The generation is billable and cannot be replayed.
  const std::string prompt = options.get("prompt");
  if (prompt.empty()) throw UsageError("--prompt is required");
  const std::string out = options.get("out");
  if (out.empty()) throw UsageError("--out is required");
  const size_t count = static_cast<size_t>(integer(options, "n", 1, 1, 10));
  const std::vector<std::string> paths = artifact_paths(out, count);
  for (const auto& path : paths) check_output(path);
  if (!generate && !options.has("image")) throw UsageError("--image is required");

  const OpenAIConfig config = media_config(options);
  require_model(config);
  OpenAIClient client(config);

  ImageResponse response;
  if (generate) {
    ImageRequest request;
    request.model = options.get("model");
    request.prompt = prompt;
    // A single image keeps the previous body. n above one is the multi-output
    // request.
    request.n = count > 1 ? static_cast<int>(count) : 0;
    request.size = options.get("size");
    add_fields(options, request.extra_body);
    request.timeout = milliseconds(options, "timeout-ms", 0);
    request.cancel = cancel;
    response = client.generate_image(request);
  } else {
    ImageEditRequest request;
    request.model = options.get("model");
    request.prompt = prompt;
    for (const auto& path : options.all("image")) {
      ImagePart part;
      part.data = read_limited(path, 64u << 20, "image");
      part.filename = basename_of(path);
      part.content_type = image_content_type(path);
      request.images.push_back(std::move(part));
    }
    for (const auto& field : options.all("field")) {
      const size_t eq = field.find('=');
      if (eq == std::string::npos || eq == 0) {
        throw UsageError("--field requires NAME=VALUE: " + field);
      }
      request.fields.emplace_back(field.substr(0, eq), field.substr(eq + 1));
    }
    // --n and --size are multipart fields on this route. They are forwarded
    // instead of dropped.
    if (options.has("n")) request.fields.emplace_back("n", std::to_string(count));
    if (options.has("size")) request.fields.emplace_back("size", options.get("size"));
    request.timeout = milliseconds(options, "timeout-ms", 0);
    request.cancel = cancel;
    response = client.edit_image(request);
  }
  if (response.images.size() != count) {
    throw Error(ErrorCode::kBadResponse,
                "expected " + std::to_string(count) + " image(s), the server returned " +
                    std::to_string(response.images.size()));
  }
  write_outputs(paths, response.images);
  return 0;
}

int video(int argc, char** argv, std::atomic<bool>* cancel) {
  std::string subcommand = argc >= 3 ? argv[2] : "";
  if (subcommand == "--help" || subcommand == "-h") {
    usage("video", std::cout);
    return 0;
  }
  const bool create = subcommand == "create";
  const bool status = subcommand == "status";
  const bool content = subcommand == "content";
  const bool remove = subcommand == "delete";
  if (!create && !status && !content && !remove) {
    std::cerr << "error: video requires create, status, content or delete\n";
    usage("video", std::cerr);
    return 2;
  }

  std::set<std::string> values = {"url", "id", "timeout-ms"};
  std::set<std::string> repeated;
  if (create) {
    values = {"url", "model", "prompt", "timeout-ms"};
    repeated = {"field"};
  } else if (content) {
    values.insert("out");
    values.insert("variant");
  }
  Options options(argc, argv, 3, values, {}, repeated);
  if (options.help) {
    usage("video", std::cout);
    return 0;
  }
  // Required arguments and the output target are checked before a request is
  // sent. A missing flag is a usage error, not a server-side rejection.
  const std::string prompt = options.get("prompt");
  if (create && prompt.empty()) throw UsageError("--prompt is required");
  if (content) {
    if (options.get("out").empty()) throw UsageError("--out is required");
    check_output(options.get("out"));
  }
  const OpenAIConfig config = media_config(options);
  if (create) require_model(config);
  OpenAIClient client(config);

  if (create) {
    VideoRequest request;
    request.model = options.get("model");
    request.prompt = prompt;
    add_fields(options, request.body);
    request.timeout = milliseconds(options, "timeout-ms", 0);
    request.cancel = cancel;
    std::cout << client.create_video(request).raw.dump() << '\n';
    return 0;
  }

  const std::string id = options.get("id");
  if (id.empty()) throw UsageError("--id is required");
  if (status) {
    std::cout << client.video_status(id, cancel).raw.dump() << '\n';
  } else if (remove) {
    std::cout << client.delete_video(id, cancel).dump() << '\n';
  } else {
    std::optional<int> variant;
    if (options.has("variant")) {
      variant = static_cast<int>(
          integer(options, "variant", 0, 0, std::numeric_limits<int>::max()));
    }
    client.download_video(id, options.get("out"), variant, cancel);
    std::cout << options.get("out") << '\n';
  }
  return 0;
}

}  // namespace

int run_cli(const std::string& command, int argc, char** argv, std::atomic<bool>* cancel) {
  try {
    if (command == "chat") return chat(argc, argv, cancel);
    if (command == "speech") return speech(argc, argv, cancel);
    if (command == "render") return render(argc, argv, cancel);
    if (command == "transcribe") return transcribe(argc, argv, cancel);
    if (command == "realtime") return realtime(argc, argv, cancel);
    if (command == "voice") return voice(argc, argv, cancel);
    if (command == "image") return image(argc, argv, cancel);
    if (command == "video") return video(argc, argv, cancel);
    throw UsageError("unknown client command: " + command);
  } catch (const UsageError& error) {
    std::cerr << "error: " << error.what() << '\n';
    usage(command, std::cerr);
    return 2;
  }
}

}  // namespace umminfer::client
