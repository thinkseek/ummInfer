// SPDX-License-Identifier: Apache-2.0
#include "video_input.hpp"

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(UMM_HAVE_LIBAV)
// The Ubuntu FFmpeg dev headers do not carry C++ extern "C" guards.
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/opt.h>
}
#endif

namespace umminfer::qwen38 {
namespace {

constexpr int kVideoMinPixels = 32768;
constexpr int kVideoMaxFramePixels = 131072;
constexpr int kVideoMaxTotalPatches = 3584;
constexpr size_t kDecoderMetadataLimit = 1u << 20;

using ProfileClock = std::chrono::steady_clock;

ProfileClock::time_point profile_started(const VideoDecodeProfile* profile) {
  return profile ? ProfileClock::now() : ProfileClock::time_point{};
}

double profile_ms(ProfileClock::time_point started) {
  return std::chrono::duration<double, std::milli>(ProfileClock::now() - started).count();
}

DecodedVideo preprocess_temporal_candidates_impl(
    const std::vector<VideoCandidate>& candidates, int src_h, int src_w,
    const VideoFrameSelection& options, VideoDecodeProfile* profile);

void set_selected_content_digests(
    DecodedVideo* out, const std::vector<std::vector<uint8_t>>& frames);

struct FrameBundle;
FrameBundle select_temporal_bundle(
    const std::vector<VideoCandidate>& candidates, int src_h, int src_w,
    const VideoFrameSelection& options, VideoDecodeProfile* profile);

struct TempFileGuard {
  std::filesystem::path path;
  ~TempFileGuard() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

std::filesystem::path temp_media_path(const char* suffix) {
  static std::atomic<uint64_t> seq{0};
  return std::filesystem::temp_directory_path() /
         ("umm-qwen38-vid-" + std::to_string(getpid()) + "-" +
          std::to_string(++seq) + suffix);
}

// Runs a POSIX child process directly (no shell) and captures bounded stdout.
// Temporal mode redirects stderr to a bounded-after-exit showinfo metadata file
// so two pipes cannot deadlock while raw RGB is drained.
std::string run_capture(const std::vector<std::string>& args, size_t max_bytes,
                        const std::filesystem::path& stderr_path = {}) {
  int pipefd[2];
  if (pipe(pipefd) != 0) {
    throw std::runtime_error("pipe() failed while invoking media decoder");
  }
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    throw std::runtime_error("fork() failed while invoking media decoder");
  }
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDOUT_FILENO);
    close(pipefd[1]);
    int devnull = -1;
    if (stderr_path.empty()) {
      devnull = open("/dev/null", O_WRONLY);
    } else {
      devnull = open(stderr_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    }
    if (devnull >= 0) {
      dup2(devnull, STDERR_FILENO);
      close(devnull);
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    execvp(argv[0], argv.data());
    _exit(127);
  }
  close(pipefd[1]);
  std::string out;
  char buf[65536];
  ssize_t n = 0;
  while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
    if (out.size() + static_cast<size_t>(n) > max_bytes) {
      close(pipefd[0]);
      int status = 0;
      waitpid(pid, &status, 0);
      throw std::runtime_error("video decoder stdout exceeded safety limit");
    }
    out.append(buf, static_cast<size_t>(n));
  }
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) ||
      WEXITSTATUS(status) != 0) {
    throw std::runtime_error("video decoder (" + args[0] + ") failed");
  }
  return out;
}

struct VideoProbe {
  int width = 0;
  int height = 0;
  double duration = 0.0;
  int64_t frame_count = 0;  // zero when the container does not declare it
  double average_fps = 0.0;
};

// Selected frames plus the metadata the packed DecodedVideo assembly needs.
// Every frame shares dst_h/dst_w (the single bounded FFmpeg scale target).
struct FrameBundle {
  std::vector<VideoFrame> frames;
  int dst_h = 0;
  int dst_w = 0;
  size_t decoded_frame_count = 0;
  bool source_indices_exact = false;
  bool has_nominal_timestamps = true;
  std::vector<size_t> selected_frame_indices;
};

// Common packed-output assembly. The frame bytes are the exact scaled RGB24
// bytes the historical paths fed to preprocess_video_frames, so the packed
// result stays byte-identical to the pre-refactor implementation. The bundle
// is consumed by value so its RGB buffers move into the packing vector
// instead of being deep-copied a second time.
DecodedVideo pack_frame_bundle(FrameBundle bundle,
                               VideoDecodeProfile* profile) {
  DecodedVideo out;
  out.decoded_frame_count = bundle.decoded_frame_count;
  out.source_indices_exact = bundle.source_indices_exact;
  out.has_nominal_timestamps = bundle.has_nominal_timestamps;
  out.selected_frame_indices = std::move(bundle.selected_frame_indices);
  out.selected_source_frame_indices.reserve(bundle.frames.size());
  out.selected_frame_timestamps.reserve(bundle.frames.size());
  std::vector<std::vector<uint8_t>> raw_frames;
  raw_frames.reserve(bundle.frames.size());
  for (VideoFrame& frame : bundle.frames) {
    out.selected_source_frame_indices.push_back(frame.source_frame_index);
    out.selected_frame_timestamps.push_back(frame.timestamp_seconds);
    raw_frames.push_back(std::move(frame.rgb));
  }
  const auto fingerprint_started = profile_started(profile);
  set_selected_content_digests(&out, raw_frames);
  if (profile) profile->content_fingerprint_ms = profile_ms(fingerprint_started);
  const auto pack_started = profile_started(profile);
  out.preprocessed = preprocess_video_frames(
      raw_frames, bundle.dst_h, bundle.dst_w, kVideoMinPixels,
      kVideoMaxFramePixels, kVideoMaxTotalPatches);
  if (profile) profile->temporal_pack_ms = profile_ms(pack_started);
  return out;
}

// Shared tail for uniform decode: pack RGB frames then emit one timestamp per
// temporal-2 slice. The fps path keeps the historical nominal mapping; the
// explicit-source path pairs the exact selected source timestamps.
DecodedVideo assemble_uniform_output(FrameBundle bundle,
                                    const VideoProbe& probe,
                                    bool explicit_source,
                                    VideoDecodeProfile* profile) {
  DecodedVideo out = pack_frame_bundle(std::move(bundle), profile);
  if (!explicit_source) {
    const int slices = out.preprocessed.grid_t;
    out.timestamps.reserve(static_cast<size_t>(slices));
    for (int s = 0; s < slices; ++s) {
      const double t_sec = slices > 1
                               ? (probe.duration * static_cast<double>(s) /
                                  static_cast<double>(slices))
                               : 0.0;
      out.timestamps.push_back(t_sec);
    }
  } else {
    out.timestamps.reserve(static_cast<size_t>(out.preprocessed.grid_t));
    for (int slice = 0; slice < out.preprocessed.grid_t; ++slice) {
      const size_t pair_first =
          std::min(static_cast<size_t>(slice * 2),
                   out.selected_frame_timestamps.size() - 1);
      out.timestamps.push_back(out.selected_frame_timestamps[pair_first]);
    }
  }
  return out;
}

VideoProbe probe_video(const std::filesystem::path& path) {
  const std::string probe = run_capture(
      {"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
       "stream=width,height,duration,nb_frames,avg_frame_rate:format=duration", "-of",
       "default=noprint_wrappers=1", path.string()},
      64u << 10);
  VideoProbe out;
  std::istringstream iss(probe);
  std::string line;
  while (std::getline(iss, line)) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq);
    const std::string val = line.substr(eq + 1);
    try {
      if (key == "width" && out.width == 0) out.width = std::stoi(val);
      else if (key == "height" && out.height == 0) out.height = std::stoi(val);
      else if (key == "duration" && out.duration <= 0.0 && val != "N/A") {
        out.duration = std::stod(val);
      } else if (key == "nb_frames" && out.frame_count == 0 && val != "N/A") {
        out.frame_count = std::stoll(val);
      } else if (key == "avg_frame_rate" && out.average_fps <= 0.0 && val != "N/A") {
        const size_t slash = val.find('/');
        if (slash == std::string::npos) {
          out.average_fps = std::stod(val);
        } else {
          const double numerator = std::stod(val.substr(0, slash));
          const double denominator = std::stod(val.substr(slash + 1));
          if (denominator > 0.0) out.average_fps = numerator / denominator;
        }
      }
    } catch (...) {
    }
  }
  if (out.width <= 0 || out.height <= 0) {
    throw std::runtime_error("video probe failed: no valid video stream found");
  }
  if (!(out.duration > 0.0) || !std::isfinite(out.duration)) out.duration = 2.0;
  if (out.frame_count < 0) out.frame_count = 0;
  if (!(out.average_fps > 0.0) || !std::isfinite(out.average_fps)) {
    out.average_fps = 0.0;
  }
  return out;
}

void target_dimensions(const VideoProbe& probe, int* dst_h, int* dst_w) {
  // Compute the exact Qwen smart_resize target (divisible by 32) once before
  // ffmpeg so ffmpeg performs the single bicubic scale and preprocessing skips
  // a second resize pass.
  smart_resize(probe.height, probe.width, 32, kVideoMinPixels,
               std::min(kVideoMaxFramePixels, (kVideoMaxTotalPatches / 4) * 256),
               dst_h, dst_w);
}

std::string read_metadata(const std::filesystem::path& path) {
  std::error_code ec;
  const uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec || size > kDecoderMetadataLimit) {
    throw std::runtime_error("video decoder metadata exceeded safety limit");
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("failed to read video decoder metadata");
  std::string out;
  out.resize(static_cast<size_t>(size));
  if (size != 0) input.read(out.data(), static_cast<std::streamsize>(size));
  if (!input && size != 0) throw std::runtime_error("truncated video decoder metadata");
  return out;
}

std::vector<double> parse_showinfo_timestamps(const std::string& metadata) {
  std::vector<double> out;
  std::istringstream lines(metadata);
  std::string line;
  while (std::getline(lines, line)) {
    if (line.find(" n:") == std::string::npos) continue;
    const size_t marker = line.find("pts_time:");
    if (marker == std::string::npos) continue;
    const char* begin = line.c_str() + marker + 9;
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin) continue;
    out.push_back(value);
  }
  return out;
}

std::string rgb_fnv1a64(const std::vector<uint8_t>& rgb) {
  uint64_t hash = 14695981039346656037ull;
  for (const uint8_t byte : rgb) {
    hash ^= byte;
    hash *= 1099511628211ull;
  }
  char text[17];
  std::snprintf(text, sizeof(text), "%016llx",
                static_cast<unsigned long long>(hash));
  return text;
}

void set_selected_content_digests(
    DecodedVideo* out, const std::vector<std::vector<uint8_t>>& frames) {
  out->selected_frame_content_fnv1a64.reserve(frames.size());
  for (const auto& frame : frames) {
    out->selected_frame_content_fnv1a64.push_back(rgb_fnv1a64(frame));
  }
}

std::vector<std::vector<uint8_t>> split_rgb_frames(const std::string& raw,
                                                   int dst_h, int dst_w) {
  const size_t frame_bytes = static_cast<size_t>(dst_w) * dst_h * 3u;
  if (frame_bytes == 0) {
    throw std::runtime_error("video decode produced a partial RGB frame");
  }
  const size_t count = raw.size() / frame_bytes;
  if (count == 0) throw std::runtime_error("video decode produced zero RGB frames");
  std::vector<std::vector<uint8_t>> frames;
  frames.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const auto* ptr = reinterpret_cast<const uint8_t*>(raw.data() + i * frame_bytes);
    frames.emplace_back(ptr, ptr + frame_bytes);
  }
  return frames;
}

FrameBundle extract_uniform_frames(const std::filesystem::path& path,
                                   const VideoProbe& probe,
                                   const VideoFrameSelection& options,
                                   VideoDecodeProfile* profile) {
  const int target_frames = options.max_frames;
  int dst_h = 0, dst_w = 0;
  target_dimensions(probe, &dst_h, &dst_w);
  const double requested_fps =
      static_cast<double>(target_frames) / std::max(0.5, probe.duration);
  // Only the historical 8-frame path retains the 0.25-fps floor. Non-default
  // budgets must not silently decode a different number on long clips.
  const double sample_fps = target_frames == kVideoFrameBudget
                                ? std::max(0.25, requested_fps)
                                : requested_fps;
  char vf[160];
  std::snprintf(vf, sizeof(vf), "fps=%.4f,scale=%d:%d:flags=bicubic", sample_fps,
                dst_w, dst_h);
  // This is intentionally the historical command and output cap. No showinfo,
  // re-timestamping, candidate analysis, or reordering occurs in uniform mode.
  const auto decode_started = profile_started(profile);
  const std::string raw = run_capture(
      {"ffmpeg", "-v", "error", "-i", path.string(), "-an", "-sn", "-dn", "-vf",
       vf, "-frames:v", std::to_string(target_frames), "-f", "rawvideo",
       "-pix_fmt", "rgb24", "pipe:1"},
      static_cast<size_t>(target_frames + 2) * static_cast<size_t>(dst_w) *
          static_cast<size_t>(dst_h) * 3u);
  if (profile) profile->ffmpeg_decode_rgb_ms = profile_ms(decode_started);
  const auto split_started = profile_started(profile);
  std::vector<std::vector<uint8_t>> frames =
      split_rgb_frames(raw, dst_h, dst_w);
  if (profile) profile->rgb_split_ms = profile_ms(split_started);

  FrameBundle bundle;
  bundle.dst_h = dst_h;
  bundle.dst_w = dst_w;
  bundle.decoded_frame_count = frames.size();
  bundle.frames.reserve(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    VideoFrame frame;
    frame.rgb = std::move(frames[i]);
    frame.width = dst_w;
    frame.height = dst_h;
    // The historical fps filter does not expose source n/PTS without changing
    // its decode command. Keep its exact pixels and report honest nominal
    // positions rather than pretending these are source frame numbers.
    frame.source_frame_index = static_cast<int64_t>(i);
    frame.timestamp_seconds =
        probe.duration * static_cast<double>(i) /
        static_cast<double>(frames.size());
    bundle.frames.push_back(std::move(frame));
    bundle.selected_frame_indices.push_back(i);
  }
  return bundle;
}

DecodedVideo decode_uniform(const std::filesystem::path& path,
                            const VideoProbe& probe,
                            const VideoFrameSelection& options,
                            VideoDecodeProfile* profile) {
  FrameBundle bundle =
      extract_uniform_frames(path, probe, options, profile);
  return assemble_uniform_output(std::move(bundle), probe, false, profile);
}

FrameBundle extract_uniform_explicit_source_frames(
    const std::filesystem::path& path, const VideoProbe& probe,
    const VideoFrameSelection& options, VideoDecodeProfile* profile) {
  // Non-default budgets select exact rounded source indices with first/last
  // anchors. select preserves source PTS, and repeated/static content cannot
  // make the source-index binding ambiguous. The default eight-frame path above
  // remains byte-identical, including its historical nominal timestamps.
  const int target = options.max_frames;
  const int64_t source_count = probe.frame_count;
  std::vector<int64_t> source_indices;
  source_indices.reserve(static_cast<size_t>(target));
  std::string select = "select='";
  for (int slot = 0; slot < target; ++slot) {
    const int64_t index =
        (slot * (source_count - 1) + (target - 1) / 2) / (target - 1);
    source_indices.push_back(index);
    if (slot != 0) select += "+";
    select += "eq(n," + std::to_string(index) + ")";
  }
  select += "'";
  int dst_h = 0, dst_w = 0;
  target_dimensions(probe, &dst_h, &dst_w);
  const std::string vf = select + ",scale=" + std::to_string(dst_w) + ":" +
                         std::to_string(dst_h) + ":flags=bicubic,showinfo";
  TempFileGuard metadata_guard;
  metadata_guard.path = temp_media_path(".log");
  const size_t output_cap = static_cast<size_t>(target + 2) *
                            static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u;
  const auto decode_started = profile_started(profile);
  const std::string raw = run_capture(
      {"ffmpeg", "-v", "info", "-i", path.string(), "-an", "-sn", "-dn",
       "-vf", vf, "-vsync", "0", "-frames:v", std::to_string(target), "-f", "rawvideo",
       "-pix_fmt", "rgb24", "pipe:1"},
      output_cap, metadata_guard.path);
  if (profile) profile->ffmpeg_decode_rgb_ms = profile_ms(decode_started);
  const auto split_started = profile_started(profile);
  std::vector<std::vector<uint8_t>> frames = split_rgb_frames(raw, dst_h, dst_w);
  if (profile) profile->rgb_split_ms = profile_ms(split_started);
  if (frames.size() > source_indices.size()) {
    throw std::runtime_error("explicit source selection exceeded its frame budget");
  }
  const std::vector<double> source_timestamps =
      parse_showinfo_timestamps(read_metadata(metadata_guard.path));

  FrameBundle bundle;
  bundle.dst_h = dst_h;
  bundle.dst_w = dst_w;
  bundle.decoded_frame_count = frames.size();
  bundle.source_indices_exact = true;
  bundle.has_nominal_timestamps = false;
  bundle.frames.reserve(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    double timestamp = probe.duration * static_cast<double>(source_indices[i]) /
                       static_cast<double>(std::max<int64_t>(1, source_count - 1));
    if (i < source_timestamps.size() && std::isfinite(source_timestamps[i])) {
      timestamp = source_timestamps[i];
    } else {
      bundle.has_nominal_timestamps = true;
    }
    VideoFrame frame;
    frame.rgb = std::move(frames[i]);
    frame.width = dst_w;
    frame.height = dst_h;
    frame.source_frame_index = source_indices[i];
    frame.timestamp_seconds = timestamp;
    bundle.frames.push_back(std::move(frame));
    bundle.selected_frame_indices.push_back(i);
  }
  return bundle;
}

DecodedVideo decode_uniform_explicit_source(const std::filesystem::path& path,
                                            const VideoProbe& probe,
                                            const VideoFrameSelection& options,
                                            VideoDecodeProfile* profile) {
  FrameBundle bundle =
      extract_uniform_explicit_source_frames(path, probe, options, profile);
  return assemble_uniform_output(std::move(bundle), probe, true, profile);
}

#if defined(UMM_HAVE_LIBAV)
struct NativeUniformResult {
  VideoProbe probe;
  FrameBundle bundle;
  bool explicit_source = false;
};

// In-process FFmpeg (libavformat/libavcodec/libavfilter) fast path for the
// uniform budgets. It runs the identical fps/select/scale filter graph the CLI
// uses, so RGB bytes and presentation timestamps match the subprocess path.
// Returns false on any unavailable/unsupported input; callers then use the
// historical ffprobe+ffmpeg pipeline unchanged.
bool extract_uniform_native(const std::filesystem::path& path,
                            const VideoFrameSelection& options,
                            VideoDecodeProfile* profile,
                            NativeUniformResult* result) {
  static const int log_level_configured = [] {
    av_log_set_level(AV_LOG_ERROR);
    return 1;
  }();
  (void)log_level_configured;
  const int target = options.max_frames;

  AVFormatContext* fmt = nullptr;
  AVCodecContext* codec = nullptr;
  AVFilterGraph* graph = nullptr;
  AVFilterContext* src_ctx = nullptr;
  AVFilterContext* sink_ctx = nullptr;
  AVFilterInOut* filter_inputs = nullptr;
  AVFilterInOut* filter_outputs = nullptr;
  AVPacket* packet = nullptr;
  AVFrame* frame = nullptr;
  AVFrame* out_frame = nullptr;

  auto cleanup = [&] {
    if (out_frame) av_frame_free(&out_frame);
    if (frame) av_frame_free(&frame);
    if (packet) av_packet_free(&packet);
    if (filter_inputs) avfilter_inout_free(&filter_inputs);
    if (filter_outputs) avfilter_inout_free(&filter_outputs);
    if (graph) avfilter_graph_free(&graph);
    if (codec) avcodec_free_context(&codec);
    if (fmt) avformat_close_input(&fmt);
  };
  // Release every C resource even if a C++ allocation throws mid-decode.
  // The explicit cleanup() calls below are idempotent (pointers are nulled).
  struct CleanupGuard {
    decltype(cleanup)& cleanup_fn;
    ~CleanupGuard() { cleanup_fn(); }
  } cleanup_guard{cleanup};

  const auto probe_started = profile_started(profile);
  if (avformat_open_input(&fmt, path.string().c_str(), nullptr, nullptr) < 0) {
    cleanup();
    return false;
  }
  if (avformat_find_stream_info(fmt, nullptr) < 0) {
    cleanup();
    return false;
  }
  const int stream_index =
      av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (stream_index < 0) {
    cleanup();
    return false;
  }
  AVStream* stream = fmt->streams[stream_index];
  AVCodecParameters* par = stream->codecpar;
  if (par->codec_type != AVMEDIA_TYPE_VIDEO || par->width <= 0 ||
      par->height <= 0) {
    cleanup();
    return false;
  }
  // The native graph does not yet replicate ffmpeg's automatic display-matrix
  // autorotation (transpose + the stored-orientation scale geometry). A
  // nonzero rotation would change every pixel versus the CLI path, so defer
  // rotated phone videos to the verified subprocess decoder.
  const int32_t* display_matrix = nullptr;
#if LIBAVFORMAT_VERSION_MAJOR >= 60
  for (int i = 0; i < par->nb_coded_side_data; ++i) {
    if (par->coded_side_data[i].type == AV_PKT_DATA_DISPLAYMATRIX) {
      display_matrix = reinterpret_cast<const int32_t*>(
          par->coded_side_data[i].data);
      break;
    }
  }
#else
  display_matrix = reinterpret_cast<const int32_t*>(
      av_stream_get_side_data(stream, AV_PKT_DATA_DISPLAYMATRIX, nullptr));
#endif
  if (display_matrix != nullptr) {
    const double theta = av_display_rotation_get(display_matrix);
    if (std::isfinite(theta) && std::fabs(theta) > 0.05) {
      cleanup();
      return false;
    }
  }

  VideoProbe probe;
  probe.width = par->width;
  probe.height = par->height;
  if (stream->duration != AV_NOPTS_VALUE && stream->duration > 0) {
    probe.duration = stream->duration * av_q2d(stream->time_base);
  } else if (fmt->duration != AV_NOPTS_VALUE && fmt->duration > 0) {
    probe.duration = static_cast<double>(fmt->duration) / AV_TIME_BASE;
  }
  // ffprobe prints duration with the default %f (six decimals) and the CLI
  // parses that text back; quantize identically so the fps=%.4f filter rate
  // and nominal timestamps cannot straddle a rounding tie.
  char duration_text[64];
  std::snprintf(duration_text, sizeof(duration_text), "%.6f", probe.duration);
  probe.duration = std::strtod(duration_text, nullptr);
  probe.frame_count = stream->nb_frames > 0 ? stream->nb_frames : 0;
  AVRational rate = stream->avg_frame_rate;
  if (rate.num <= 0 || rate.den <= 0) rate = stream->r_frame_rate;
  if (rate.num > 0 && rate.den > 0) probe.average_fps = av_q2d(rate);
  if (!(probe.duration > 0.0) || !std::isfinite(probe.duration)) {
    probe.duration = 2.0;
  }
  if (probe.frame_count < 0) probe.frame_count = 0;
  if (!(probe.average_fps > 0.0) || !std::isfinite(probe.average_fps)) {
    probe.average_fps = 0.0;
  }
  if (profile) profile->probe_ms = profile_ms(probe_started);

  const bool explicit_source =
      (target == 4 || target == kVideoMaxFrameBudget) &&
      probe.frame_count >= target;
  int dst_h = 0;
  int dst_w = 0;
  target_dimensions(probe, &dst_h, &dst_w);

  std::vector<int64_t> source_indices;
  std::string filter_graph;
  if (explicit_source) {
    const int64_t source_count = probe.frame_count;
    source_indices.reserve(static_cast<size_t>(target));
    std::string select = "select='";
    for (int slot = 0; slot < target; ++slot) {
      const int64_t index =
          (static_cast<int64_t>(slot) * (source_count - 1) +
           (target - 1) / 2) /
          (target - 1);
      source_indices.push_back(index);
      if (slot != 0) select += "+";
      select += "eq(n," + std::to_string(index) + ")";
    }
    select += "'";
    filter_graph = select + ",scale=" + std::to_string(dst_w) + ":" +
                   std::to_string(dst_h) + ":flags=bicubic";
  } else {
    const double requested_fps =
        static_cast<double>(target) / std::max(0.5, probe.duration);
    // Only the historical 8-frame path retains the 0.25-fps floor.
    const double sample_fps = target == kVideoFrameBudget
                                  ? std::max(0.25, requested_fps)
                                  : requested_fps;
    char vf[160];
    std::snprintf(vf, sizeof(vf), "fps=%.4f,scale=%d:%d:flags=bicubic",
                  sample_fps, dst_w, dst_h);
    filter_graph = vf;
  }

  const auto decode_started = profile_started(profile);
  const AVCodec* decoder = avcodec_find_decoder(par->codec_id);
  if (!decoder) {
    cleanup();
    return false;
  }
  codec = avcodec_alloc_context3(decoder);
  if (!codec || avcodec_parameters_to_context(codec, par) < 0 ||
      avcodec_open2(codec, decoder, nullptr) < 0) {
    cleanup();
    return false;
  }

  graph = avfilter_graph_alloc();
  const AVFilter* buffer_src = avfilter_get_by_name("buffer");
  const AVFilter* buffer_sink = avfilter_get_by_name("buffersink");
  if (!graph || !buffer_src || !buffer_sink) {
    cleanup();
    return false;
  }
  const AVRational src_time_base =
      codec->time_base.num > 0 ? codec->time_base : stream->time_base;
  char source_args[256];
  std::snprintf(source_args, sizeof(source_args),
                "video_size=%dx%d:pix_fmt=%d:time_base=%d/%d:pixel_aspect=%d/%d",
                par->width, par->height, static_cast<int>(par->format),
                src_time_base.num, src_time_base.den,
                par->sample_aspect_ratio.num > 0
                    ? par->sample_aspect_ratio.num
                    : 1,
                par->sample_aspect_ratio.den > 0
                    ? par->sample_aspect_ratio.den
                    : 1);
  if (avfilter_graph_create_filter(&src_ctx, buffer_src, "in", source_args,
                                   nullptr, graph) < 0) {
    cleanup();
    return false;
  }
  // Allocate the sink without initializing it so pix_fmts is set before init;
  // FFmpeg >= 8 rejects changing pix_fmts after avfilter_graph_create_filter.
  sink_ctx = avfilter_graph_alloc_filter(graph, buffer_sink, "out");
  if (!sink_ctx) {
    cleanup();
    return false;
  }
  enum AVPixelFormat sink_formats[] = {AV_PIX_FMT_RGB24, AV_PIX_FMT_NONE};
  if (av_opt_set_int_list(sink_ctx, "pix_fmts", sink_formats,
                          AV_PIX_FMT_NONE, AV_OPT_SEARCH_CHILDREN) < 0 ||
      avfilter_init_dict(sink_ctx, nullptr) < 0) {
    cleanup();
    return false;
  }
  filter_outputs = avfilter_inout_alloc();
  filter_inputs = avfilter_inout_alloc();
  if (!filter_outputs || !filter_inputs) {
    cleanup();
    return false;
  }
  filter_outputs->name = av_strdup("in");
  filter_outputs->filter_ctx = src_ctx;
  filter_outputs->pad_idx = 0;
  filter_outputs->next = nullptr;
  filter_inputs->name = av_strdup("out");
  filter_inputs->filter_ctx = sink_ctx;
  filter_inputs->pad_idx = 0;
  filter_inputs->next = nullptr;
  if (!filter_outputs->name || !filter_inputs->name ||
      avfilter_graph_parse_ptr(graph, filter_graph.c_str(), &filter_inputs,
                               &filter_outputs, nullptr) < 0 ||
      avfilter_graph_config(graph, nullptr) < 0) {
    cleanup();
    return false;
  }

  packet = av_packet_alloc();
  frame = av_frame_alloc();
  out_frame = av_frame_alloc();
  if (!packet || !frame || !out_frame) {
    cleanup();
    return false;
  }

  std::vector<std::vector<uint8_t>> rgb_frames;
  std::vector<double> output_pts;
  rgb_frames.reserve(static_cast<size_t>(target));
  output_pts.reserve(static_cast<size_t>(target));
  bool reached_limit = false;
  auto pull_filtered = [&]() {
    while (!reached_limit &&
           av_buffersink_get_frame(sink_ctx, out_frame) >= 0) {
      const int w = out_frame->width;
      const int h = out_frame->height;
      const size_t row_bytes = static_cast<size_t>(w) * 3u;
      std::vector<uint8_t> rgb(row_bytes * static_cast<size_t>(h));
      for (int y = 0; y < h; ++y) {
        std::memcpy(rgb.data() + static_cast<size_t>(y) * row_bytes,
                    out_frame->data[0] +
                        static_cast<size_t>(y) * out_frame->linesize[0],
                    row_bytes);
      }
      const AVRational sink_tb = av_buffersink_get_time_base(sink_ctx);
      double pts = -1.0;
      if (out_frame->pts != AV_NOPTS_VALUE && sink_tb.den > 0) {
        pts = out_frame->pts * av_q2d(sink_tb);
      }
      rgb_frames.push_back(std::move(rgb));
      output_pts.push_back(pts);
      av_frame_unref(out_frame);
      if (static_cast<int>(rgb_frames.size()) >= target) reached_limit = true;
    }
  };

  int read_rc;
  while (!reached_limit && (read_rc = av_read_frame(fmt, packet)) >= 0) {
    if (packet->stream_index == stream_index) {
      if (avcodec_send_packet(codec, packet) >= 0) {
        while (avcodec_receive_frame(codec, frame) == 0) {
          if (av_buffersrc_add_frame(src_ctx, frame) >= 0) pull_filtered();
          av_frame_unref(frame);
          if (reached_limit) break;
        }
      }
    }
    av_packet_unref(packet);
  }
  if (!reached_limit) {
    avcodec_send_packet(codec, nullptr);
    while (avcodec_receive_frame(codec, frame) == 0) {
      if (av_buffersrc_add_frame(src_ctx, frame) >= 0) pull_filtered();
      av_frame_unref(frame);
    }
    if (av_buffersrc_add_frame(src_ctx, nullptr) >= 0) pull_filtered();
  }
  if (profile) profile->ffmpeg_decode_rgb_ms = profile_ms(decode_started);

  if (rgb_frames.empty()) {
    cleanup();
    return false;
  }

  FrameBundle bundle;
  bundle.dst_h = dst_h;
  bundle.dst_w = dst_w;
  bundle.decoded_frame_count = rgb_frames.size();
  bundle.frames.reserve(rgb_frames.size());
  bundle.selected_frame_indices.reserve(rgb_frames.size());
  if (!explicit_source) {
    bundle.source_indices_exact = false;
    bundle.has_nominal_timestamps = true;
    const double count = static_cast<double>(rgb_frames.size());
    for (size_t i = 0; i < rgb_frames.size(); ++i) {
      VideoFrame video_frame;
      video_frame.rgb = std::move(rgb_frames[i]);
      video_frame.width = dst_w;
      video_frame.height = dst_h;
      video_frame.source_frame_index = static_cast<int64_t>(i);
      video_frame.timestamp_seconds =
          probe.duration * static_cast<double>(i) / count;
      bundle.frames.push_back(std::move(video_frame));
      bundle.selected_frame_indices.push_back(i);
    }
  } else {
    bundle.source_indices_exact = true;
    bool has_nominal = false;
    const int64_t source_count = probe.frame_count;
    for (size_t i = 0; i < rgb_frames.size(); ++i) {
      const int64_t source_index =
          i < source_indices.size() ? source_indices[i]
                                    : static_cast<int64_t>(i);
      double timestamp = -1.0;
      if (i < output_pts.size() && std::isfinite(output_pts[i]) &&
          output_pts[i] >= 0.0) {
        // Match showinfo's pts_time text exactly: it prints with %g and six
        // significant digits, which the CLI path parses back via strtod.
        char pts_text[32];
        std::snprintf(pts_text, sizeof(pts_text), "%.6g", output_pts[i]);
        timestamp = std::strtod(pts_text, nullptr);
      } else {
        timestamp = probe.duration * static_cast<double>(source_index) /
                    static_cast<double>(std::max<int64_t>(1, source_count - 1));
        has_nominal = true;
      }
      VideoFrame video_frame;
      video_frame.rgb = std::move(rgb_frames[i]);
      video_frame.width = dst_w;
      video_frame.height = dst_h;
      video_frame.source_frame_index = source_index;
      video_frame.timestamp_seconds = timestamp;
      bundle.frames.push_back(std::move(video_frame));
      bundle.selected_frame_indices.push_back(i);
    }
    bundle.has_nominal_timestamps = has_nominal;
  }

  result->probe = probe;
  result->bundle = std::move(bundle);
  result->explicit_source = explicit_source;
  cleanup();
  return true;
}
#endif  // UMM_HAVE_LIBAV

FrameBundle extract_temporal_frames(const std::filesystem::path& path,
                                    const VideoProbe& probe,
                                    const VideoFrameSelection& options,
                                    VideoDecodeProfile* profile) {
  int dst_h = 0, dst_w = 0;
  target_dimensions(probe, &dst_h, &dst_w);
  int64_t source_frames = probe.frame_count;
  if (source_frames == 0 && probe.average_fps > 0.0) {
    const double estimate = probe.duration * probe.average_fps;
    if (std::isfinite(estimate) && estimate > 0.0 && estimate < 9.0e18) {
      source_frames = static_cast<int64_t>(std::llround(estimate));
    }
  }
  const bool preserve_source_pts = source_frames > 0;
  int64_t source_stride = 0;
  std::string vf;
  if (preserve_source_pts) {
    // select+n refers to decoded source order and does not rewrite PTS. A
    // declared/estimated stride covers the whole clip while -frames:v enforces
    // the same hard output ceiling as the unknown-metadata fallback.
    const int64_t limit = options.max_candidate_frames;
    const int64_t stride = std::max<int64_t>(1, source_frames / limit +
                                                   (source_frames % limit != 0));
    source_stride = stride;
    vf = "select='not(mod(n," + std::to_string(stride) +
         "))',scale=" + std::to_string(dst_w) + ":" + std::to_string(dst_h) +
         ":flags=bicubic,showinfo";
  } else {
    const double candidate_fps =
        std::max(0.25, static_cast<double>(options.max_candidate_frames) /
                           std::max(0.5, probe.duration));
    char fallback_vf[192];
    std::snprintf(fallback_vf, sizeof(fallback_vf),
                  "fps=%.4f,scale=%d:%d:flags=bicubic,showinfo", candidate_fps,
                  dst_w, dst_h);
    vf = fallback_vf;
  }
  TempFileGuard metadata_guard;
  metadata_guard.path = temp_media_path(".log");
  // The bound is computed from the already smart-resized dimensions and the
  // hard candidate ceiling before run_capture allocates its stdout string.
  const size_t output_cap =
      static_cast<size_t>(options.max_candidate_frames + 2) *
      static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u;
  std::vector<std::string> args{"ffmpeg", "-v", "info", "-i", path.string(),
                                "-an", "-sn", "-dn", "-vf", vf};
  if (preserve_source_pts) args.insert(args.end(), {"-vsync", "0"});
  args.insert(args.end(), {"-frames:v", std::to_string(options.max_candidate_frames),
                           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"});
  const auto decode_started = profile_started(profile);
  const std::string raw = run_capture(args, output_cap, metadata_guard.path);
  if (profile) profile->ffmpeg_decode_rgb_ms = profile_ms(decode_started);
  const auto split_started = profile_started(profile);
  std::vector<std::vector<uint8_t>> frames =
      split_rgb_frames(raw, dst_h, dst_w);
  if (profile) profile->rgb_split_ms = profile_ms(split_started);
  const std::vector<double> source_timestamps =
      parse_showinfo_timestamps(read_metadata(metadata_guard.path));

  std::vector<VideoCandidate> candidates;
  candidates.reserve(frames.size());
  bool has_nominal_timestamps = false;
  for (size_t i = 0; i < frames.size(); ++i) {
    double timestamp = probe.duration * static_cast<double>(i) /
                       static_cast<double>(frames.size());
    if (i < source_timestamps.size() && std::isfinite(source_timestamps[i])) {
      timestamp = source_timestamps[i];
    } else {
      has_nominal_timestamps = true;
    }
    // A short decode or missing showinfo rows is a decode gap, not permission
    // to allocate more frames or synthesize extra content. Keep valid frames
    // and use deterministic nominal timestamps only for missing/non-finite PTS.
    const int64_t source_index = preserve_source_pts
                                     ? static_cast<int64_t>(i) * source_stride
                                     : -1;
    candidates.push_back(VideoCandidate{std::move(frames[i]), timestamp, source_index});
  }
  FrameBundle bundle =
      select_temporal_bundle(candidates, dst_h, dst_w, options, profile);
  bundle.source_indices_exact = preserve_source_pts;
  bundle.has_nominal_timestamps = has_nominal_timestamps;
  return bundle;
}

DecodedVideo decode_temporal(const std::filesystem::path& path,
                             const VideoProbe& probe,
                             const VideoFrameSelection& options,
                             VideoDecodeProfile* profile) {
  FrameBundle bundle = extract_temporal_frames(path, probe, options, profile);
  DecodedVideo out = pack_frame_bundle(std::move(bundle), profile);
  out.timestamps.reserve(static_cast<size_t>(out.preprocessed.grid_t));
  for (int slice = 0; slice < out.preprocessed.grid_t; ++slice) {
    const size_t pair_first = std::min(static_cast<size_t>(slice * 2),
                                       out.selected_frame_timestamps.size() - 1);
    out.timestamps.push_back(out.selected_frame_timestamps[pair_first]);
  }
  return out;
}

FrameBundle select_temporal_bundle(
    const std::vector<VideoCandidate>& candidates, int src_h, int src_w,
    const VideoFrameSelection& options, VideoDecodeProfile* profile) {
  validate_video_frame_selection(options);
  if (options.policy != VideoFramePolicy::kTemporal) {
    throw std::invalid_argument("temporal selection requires temporal policy");
  }
  if (candidates.empty()) {
    throw std::invalid_argument("temporal selection requires at least one candidate");
  }
  if (candidates.size() > static_cast<size_t>(options.max_candidate_frames)) {
    throw std::invalid_argument("temporal candidates exceed the configured frame budget");
  }
  const auto analysis_started = profile_started(profile);
  const std::vector<TemporalFrameScore> scores =
      analyze_temporal_frames(candidates, src_h, src_w);
  if (profile) profile->temporal_analysis_ms = profile_ms(analysis_started);
  const auto selection_started = profile_started(profile);
  const std::vector<size_t> selected = select_temporal_keyframes(scores, options);
  if (profile) profile->frame_selection_ms = profile_ms(selection_started);
  if (selected.empty() || selected.size() > static_cast<size_t>(options.max_frames)) {
    throw std::runtime_error("temporal selection violated the frame budget");
  }

  FrameBundle bundle;
  bundle.dst_h = src_h;
  bundle.dst_w = src_w;
  bundle.decoded_frame_count = candidates.size();
  bundle.selected_frame_indices = selected;
  bundle.frames.reserve(selected.size());
  const auto copy_started = profile_started(profile);
  for (size_t index : selected) {
    VideoFrame frame;
    frame.rgb = candidates[index].rgb;
    frame.width = src_w;
    frame.height = src_h;
    frame.source_frame_index = candidates[index].source_frame_index >= 0
                                   ? candidates[index].source_frame_index
                                   : static_cast<int64_t>(index);
    frame.timestamp_seconds = candidates[index].timestamp_seconds;
    bundle.frames.push_back(std::move(frame));
  }
  if (profile) profile->selection_copy_ms = profile_ms(copy_started);
  return bundle;
}

DecodedVideo preprocess_temporal_candidates_impl(
    const std::vector<VideoCandidate>& candidates, int src_h, int src_w,
    const VideoFrameSelection& options, VideoDecodeProfile* profile) {
  FrameBundle bundle =
      select_temporal_bundle(candidates, src_h, src_w, options, profile);
  DecodedVideo out = pack_frame_bundle(std::move(bundle), profile);
  out.timestamps.reserve(static_cast<size_t>(out.preprocessed.grid_t));
  for (int slice = 0; slice < out.preprocessed.grid_t; ++slice) {
    const size_t pair_first = std::min(static_cast<size_t>(slice * 2),
                                       out.selected_frame_timestamps.size() - 1);
    out.timestamps.push_back(out.selected_frame_timestamps[pair_first]);
  }
  return out;
}

}  // namespace

DecodedVideo preprocess_temporal_candidates(
    const std::vector<VideoCandidate>& candidates, int src_h, int src_w,
    const VideoFrameSelection& options) {
  return preprocess_temporal_candidates_impl(candidates, src_h, src_w, options, nullptr);
}

DecodedVideo decode_video_bytes_profiled(std::string_view bytes,
                                         const VideoFrameSelection& options,
                                         VideoDecodeProfile* profile) {
  const auto total_started = profile_started(profile);
  validate_video_frame_selection(options);
  if (bytes.empty()) throw std::invalid_argument("video input is empty");
  TempFileGuard guard;
  guard.path = temp_media_path(".mp4");
  {
    const auto write_started = profile_started(profile);
    std::ofstream f(guard.path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("failed to create temp file for video decode");
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("failed to write temp file for video decode");
    if (profile) profile->input_write_ms = profile_ms(write_started);
  }
#if defined(UMM_HAVE_LIBAV)
  if (options.policy == VideoFramePolicy::kUniform) {
    NativeUniformResult native;
    if (extract_uniform_native(guard.path, options, profile, &native)) {
      DecodedVideo out = assemble_uniform_output(
          std::move(native.bundle), native.probe, native.explicit_source,
          profile);
      if (profile) profile->total_ms = profile_ms(total_started);
      return out;
    }
  }
#endif
  const auto probe_started = profile_started(profile);
  const VideoProbe probe = probe_video(guard.path);
  if (profile) profile->probe_ms = profile_ms(probe_started);
  DecodedVideo out;
  if (options.policy == VideoFramePolicy::kUniform) {
    if ((options.max_frames == 4 || options.max_frames == kVideoMaxFrameBudget) &&
        probe.frame_count >= options.max_frames) {
      out = decode_uniform_explicit_source(guard.path, probe, options, profile);
    } else {
      out = decode_uniform(guard.path, probe, options, profile);
    }
  } else {
    out = decode_temporal(guard.path, probe, options, profile);
  }
  if (profile) profile->total_ms = profile_ms(total_started);
  return out;
}

DecodedVideo decode_video_bytes(std::string_view bytes,
                                const VideoFrameSelection& options) {
  return decode_video_bytes_profiled(bytes, options, nullptr);
}

DecodedVideoFrames decode_video_frames_bytes(
    std::string_view bytes, const VideoFrameSelection& options) {
  validate_video_frame_selection(options);
  if (bytes.empty()) throw std::invalid_argument("video input is empty");
  TempFileGuard guard;
  guard.path = temp_media_path(".mp4");
  {
    std::ofstream f(guard.path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("failed to create temp file for video decode");
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("failed to write temp file for video decode");
  }
#if defined(UMM_HAVE_LIBAV)
  if (options.policy == VideoFramePolicy::kUniform) {
    NativeUniformResult native;
    if (extract_uniform_native(guard.path, options, nullptr, &native)) {
      DecodedVideoFrames out;
      out.frames = std::move(native.bundle.frames);
      out.decoded_frame_count = native.bundle.decoded_frame_count;
      out.source_indices_exact = native.bundle.source_indices_exact;
      out.has_nominal_timestamps = native.bundle.has_nominal_timestamps;
      out.selected_frame_indices = std::move(native.bundle.selected_frame_indices);
      return out;
    }
  }
#endif
  const VideoProbe probe = probe_video(guard.path);
  FrameBundle bundle;
  if (options.policy == VideoFramePolicy::kUniform) {
    if ((options.max_frames == 4 || options.max_frames == kVideoMaxFrameBudget) &&
        probe.frame_count >= options.max_frames) {
      bundle = extract_uniform_explicit_source_frames(guard.path, probe, options,
                                                     nullptr);
    } else {
      bundle = extract_uniform_frames(guard.path, probe, options, nullptr);
    }
  } else {
    bundle = extract_temporal_frames(guard.path, probe, options, nullptr);
  }
  DecodedVideoFrames out;
  out.frames = std::move(bundle.frames);
  out.decoded_frame_count = bundle.decoded_frame_count;
  out.source_indices_exact = bundle.source_indices_exact;
  out.has_nominal_timestamps = bundle.has_nominal_timestamps;
  out.selected_frame_indices = std::move(bundle.selected_frame_indices);
  return out;
}

}  // namespace umminfer::qwen38
