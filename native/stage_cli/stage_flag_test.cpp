// SPDX-License-Identifier: Apache-2.0
// Host checks for the stage-specific CLI hooks: the shared integer parser and
// the video stage's flag set. Links video_stage.cpp, so the checks run against
// the same parse_stage_flag the executable uses.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "stage_kind.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
  if (!cond) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
  }
}

template <typename Fn>
bool throws_runtime(Fn fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

void test_parse_stage_int() {
  using umminfer::stage::parse_stage_int;
  check(parse_stage_int("0", "--fps") == 0, "zero accepted");
  check(parse_stage_int("16", "--fps") == 16, "16 accepted");
  check(throws_runtime([] { (void)parse_stage_int("-1", "--fps"); }),
        "negative rejected");
  check(throws_runtime([] { (void)parse_stage_int("16x", "--fps"); }),
        "trailing text rejected");
  check(throws_runtime([] { (void)parse_stage_int("", "--fps"); }),
        "empty rejected");
  check(throws_runtime([] { (void)parse_stage_int("abc", "--fps"); }),
        "non-numeric rejected");
}

void test_video_flags_accepted() {
  using umminfer::stage::parse_stage_flag;
  umminfer::stage::StageOptions options;
  check(parse_stage_flag("video-backend", "contract-stub", options),
        "--video-backend accepted");
  check(options.video_backend == "contract-stub", "--video-backend stored");
  check(parse_stage_flag("size", "704x480", options), "--size accepted");
  check(options.image_size == "704x480", "--size stored");
  check(parse_stage_flag("fps", "16", options), "--fps accepted");
  check(options.video_fps == 16, "--fps stored");
  check(parse_stage_flag("max-seconds", "2", options), "--max-seconds accepted");
  check(options.video_max_seconds == 2, "--max-seconds stored");
  check(parse_stage_flag("max-frames", "29", options), "--max-frames accepted");
  check(options.max_frames == 29, "--max-frames stored");
  check(parse_stage_flag("steps", "4", options), "--steps accepted");
  check(options.steps == 4, "--steps stored");
  check(parse_stage_flag("step-delay-ms", "250", options),
        "--step-delay-ms accepted");
  check(options.video_step_delay_ms == 250, "--step-delay-ms stored");
  check(parse_stage_flag("ffmpeg-bin", "/usr/bin/ffmpeg", options),
        "--ffmpeg-bin accepted");
  check(options.ffmpeg_bin == "/usr/bin/ffmpeg", "--ffmpeg-bin stored");
  check(options.video_teacache_thresh == 0.0f,
        "--teacache-thresh defaults to 0.0 (off)");
  check(parse_stage_flag("teacache-thresh", "0.15", options),
        "--teacache-thresh 0.15 accepted");
  check(std::fabs(options.video_teacache_thresh - 0.15f) < 1e-6f,
        "--teacache-thresh 0.15 stored");
  check(parse_stage_flag("teacache-thresh", "0", options) &&
            options.video_teacache_thresh == 0.0f,
        "--teacache-thresh 0 accepted");
  check(parse_stage_flag("teacache-thresh", "1.0", options) &&
            options.video_teacache_thresh == 1.0f,
        "--teacache-thresh 1.0 accepted");
  check(options.video_teacache_schedule.empty(),
        "--teacache-schedule defaults to empty (engine legacy)");
  for (const char* name : {"legacy", "boundary2", "w4"}) {
    umminfer::stage::StageOptions scheduled;
    const std::string label = std::string("--teacache-schedule ") + name +
                              " accepted";
    check(parse_stage_flag("teacache-schedule", name, scheduled) &&
              scheduled.video_teacache_schedule == name,
          label.c_str());
  }
  check(parse_stage_flag("teacache-schedule", "w4-calibrated", options) &&
            options.video_teacache_schedule == "w4-calibrated",
        "--teacache-schedule w4-calibrated alias accepted");
}

void test_video_flags_invalid_value() {
  using umminfer::stage::parse_stage_flag;
  umminfer::stage::StageOptions options;
  check(throws_runtime([&] { (void)parse_stage_flag("fps", "-4", options); }),
        "--fps rejects a negative value");
  check(throws_runtime([&] { (void)parse_stage_flag("steps", "many", options); }),
        "--steps rejects a non-numeric value");
  check(throws_runtime([&] {
          (void)parse_stage_flag("teacache-thresh", "-0.1", options);
        }),
        "--teacache-thresh rejects -0.1");
  check(throws_runtime([&] {
          (void)parse_stage_flag("teacache-thresh", "1.5", options);
        }),
        "--teacache-thresh rejects 1.5");
  check(throws_runtime([&] {
          (void)parse_stage_flag("teacache-thresh", "nan", options);
        }),
        "--teacache-thresh rejects nan");
  check(throws_runtime([&] {
          (void)parse_stage_flag("teacache-thresh", "inf", options);
        }),
        "--teacache-thresh rejects inf");
  check(throws_runtime([&] {
          (void)parse_stage_flag("teacache-thresh", "0.15x", options);
        }),
        "--teacache-thresh rejects trailing garbage");
  check(throws_runtime([&] {
          (void)parse_stage_flag("teacache-thresh", "", options);
        }),
        "--teacache-thresh rejects empty string");
  check(throws_runtime([&] {
          (void)parse_stage_flag("teacache-schedule", "bogus", options);
        }),
        "--teacache-schedule rejects unknown policy");
  check(throws_runtime([&] {
          (void)parse_stage_flag("teacache-schedule", "", options);
        }),
        "--teacache-schedule rejects empty string");
}

void test_video_rejects_other_stage_flags() {
  using umminfer::stage::parse_stage_flag;
  umminfer::stage::StageOptions options;
  check(!parse_stage_flag("image-backend", "2512", options),
        "--image-backend is image-only");
  check(!parse_stage_flag("batch-size", "4", options),
        "--batch-size is qwen38-only");
  check(!parse_stage_flag("max-new-tokens", "64", options),
        "--max-new-tokens is text-only");
  check(!parse_stage_flag("max-seq", "2048", options),
        "--max-seq is text-only");
  check(!parse_stage_flag("gpu", "0", options), "transport flags are not stage flags");
}

void test_usage_flags() {
  using umminfer::stage::stage_usage_flags;
  const std::string usage = stage_usage_flags();
  check(usage.find("--video-backend") != std::string::npos,
        "usage lists --video-backend");
  check(usage.find("--ffmpeg-bin") != std::string::npos,
        "usage lists --ffmpeg-bin");
  check(usage.find("--teacache-thresh") != std::string::npos,
        "usage lists --teacache-thresh");
  check(usage.find("--teacache-schedule") != std::string::npos,
        "usage lists --teacache-schedule");
  check(usage.find("--image-backend") == std::string::npos,
        "usage omits --image-backend");
  check(usage.empty() || usage.back() == ' ', "usage fragment ends with a space");
}

}  // namespace

int main() {
  test_parse_stage_int();
  test_video_flags_accepted();
  test_video_flags_invalid_value();
  test_video_rejects_other_stage_flags();
  test_usage_flags();
  if (g_failures) {
    std::printf("%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all stage flag checks passed\n");
  return 0;
}
