// SPDX-License-Identifier: Apache-2.0
// Zero-CUDA host checks for the h3-unified flag contract. Includes the parser
// section of h3_unified_main.cpp directly so the tests run against the exact
// parse_unified_flags the executable uses, on macOS and Ubuntu CI.
#define UMM_H3_UNIFIED_FLAG_TEST
#include "h3_unified_main.cpp"
#include "h3_media_inputs.hpp"

#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
  if (!cond) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
  }
}

using umminfer::stage::unified::FlagParse;
using umminfer::stage::unified::UnifiedConfig;
using umminfer::stage::unified::parse_unified_flags;

std::vector<std::string> base_args() {
  return {
      "--kind", "h3-unified",
      "--image-model", "/models/MiniMax-H3-Image",
      "--video-model", "/models/MiniMax-H3",
      "--image-recv-endpoint", "ipc:///tmp/u/image",
      "--video-recv-endpoint", "ipc:///tmp/u/video",
      "--coordinator-endpoint", "ipc:///tmp/u/done",
      "--abort-endpoint", "ipc:///tmp/u/abort",
      "--text-gpu", "1", "--image-gpu", "0", "--video-gpu", "0",
  };
}

// Parse with one argument list and return the status; cfg is optional output.
FlagParse parse(const std::vector<std::string>& args, UnifiedConfig* cfg = nullptr,
                std::string* error = nullptr) {
  UnifiedConfig local;
  UnifiedConfig& target = cfg != nullptr ? *cfg : local;
  std::string local_error;
  std::string& err = error != nullptr ? *error : local_error;
  return parse_unified_flags(args, target, err);
}

void test_valid_minimal_and_defaults() {
  UnifiedConfig cfg;
  std::string error;
  check(parse(base_args(), &cfg, &error) == FlagParse::Ok,
        ("base args accepted: " + error).c_str());
  check(cfg.kind == "h3-unified", "kind stored");
  check(cfg.image_name == "image" && cfg.video_name == "video",
        "default entry names");
  check(cfg.text_gpu == 1 && cfg.image_gpu == 0 && cfg.video_gpu == 0,
        "gpu ids stored");
  check(cfg.image_dit_gpu2 == -1 && cfg.video_dit_gpu2 == -1,
        "dit gpu2 defaults off");
  check(!cfg.fp8, "fp8 defaults off");
  check(!cfg.image_private_text, "image private text defaults off");
  check(cfg.image_size == "1024x1024" && cfg.video_size == "512x288",
        "default sizes");
  check(cfg.video_steps == 20, "default video steps");
  check(cfg.teacache == 0.0f, "default teacache");
}

void test_all_options() {
  auto args = base_args();
  const std::vector<std::string> extra = {
      "--image-name", "img", "--video-name", "vid",
      "--image-dit-gpu2", "2", "--video-dit-gpu2", "3",
      "--fp8", "1", "--image-private-text", "1",
      "--image-size", "1024x1024", "--video-size", "768x448",
      "--video-steps", "12", "--teacache", "0.06",
      "--image-kernel-reload-endpoint", "ipc:///tmp/u/img-rel",
      "--video-kernel-reload-endpoint", "tcp://127.0.0.1:19001",
  };
  args.insert(args.end(), extra.begin(), extra.end());
  UnifiedConfig cfg;
  check(parse(args, &cfg) == FlagParse::Ok, "all options accepted");
  check(cfg.image_name == "img" && cfg.video_name == "vid", "custom names");
  check(cfg.image_dit_gpu2 == 2 && cfg.video_dit_gpu2 == 3, "dit gpu2 stored");
  check(cfg.fp8, "fp8 enabled");
  check(cfg.image_private_text, "image private text enabled");
  check(cfg.video_size == "768x448" && cfg.video_steps == 12,
        "video size/steps stored");
  check(cfg.teacache > 0.059f && cfg.teacache < 0.061f, "teacache stored");
  check(cfg.image_reload == "ipc:///tmp/u/img-rel" &&
            cfg.video_reload == "tcp://127.0.0.1:19001",
        "reload endpoints stored");
}

void test_help_exits() {
  check(parse({"--help"}) == FlagParse::Help, "--help is Help");
  check(parse({"-h"}) == FlagParse::Help, "-h is Help");
  // Help is handled before any flag consumes the next token.
  check(parse({"--help", "--bogus"}) == FlagParse::Help,
        "--help first wins over trailing flags");
}

void test_missing_required_fail_closed() {
  const std::vector<std::string> required = {
      "--kind", "--image-model", "--video-model", "--image-recv-endpoint",
      "--video-recv-endpoint", "--coordinator-endpoint", "--abort-endpoint",
      "--text-gpu", "--image-gpu", "--video-gpu"};
  for (const auto& flag : required) {
    auto args = base_args();
    // Remove the flag and its value from the base list.
    for (size_t i = 0; i < args.size(); ++i) {
      if (args[i] == flag) {
        args.erase(args.begin() + i, args.begin() + i + 2);
        break;
      }
    }
    std::string error;
    check(parse(args, nullptr, &error) == FlagParse::Error,
          ("missing " + flag + " rejected").c_str());
    check(!error.empty(), ("missing " + flag + " carries an error").c_str());
  }
}

void test_bad_kind_and_unknown_flag() {
  auto wrong = base_args();
  wrong[1] = "h3-image";
  check(parse(wrong) == FlagParse::Error, "wrong kind rejected");
  auto no_kind = base_args();
  no_kind.erase(no_kind.begin(), no_kind.begin() + 2);
  check(parse(no_kind) == FlagParse::Error, "missing kind rejected");
  auto unknown = base_args();
  unknown.insert(unknown.end(), {"--batch-size", "4"});
  check(parse(unknown) == FlagParse::Error, "unknown flag rejected");
  auto missing_value = base_args();
  missing_value.push_back("--fp8");
  check(parse(missing_value) == FlagParse::Error, "flag without value rejected");
  check(parse({"nonsense"}) == FlagParse::Error, "positional arg rejected");
}

void test_bad_gpus() {
  for (const char* bad : {"-1", "abc", "1.5", ""}) {
    for (const char* flag : {"--text-gpu", "--image-gpu", "--video-gpu"}) {
      auto args = base_args();
      for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == flag) {
          args[i + 1] = bad;
          break;
        }
      }
      check(parse(args) == FlagParse::Error,
            (std::string("bad gpu ") + flag + "=" + bad).c_str());
    }
  }
}

void test_bad_sizes() {
  for (const char* bad :
       {"abc", "1024x", "x1024", "1024x1024x", "100x100", "200x200",
        "4096x4096", "1023x1024", "1024x1023"}) {
    auto args = base_args();
    args.insert(args.end(), {"--image-size", bad});
    check(parse(args) == FlagParse::Error,
          (std::string("bad image size ") + bad).c_str());
  }
  for (const char* bad : {"512x28", "100x100", "129x128", "2048x1024",
                          "512x289", "wxh"}) {
    auto args = base_args();
    args.insert(args.end(), {"--video-size", bad});
    check(parse(args) == FlagParse::Error,
          (std::string("bad video size ") + bad).c_str());
  }
  // Boundary-valid sizes pass.
  for (const char* ok : {"256x256", "2048x2048", "1024x1024"}) {
    auto args = base_args();
    args.insert(args.end(), {"--image-size", ok});
    check(parse(args) == FlagParse::Ok,
          (std::string("image size accepted ") + ok).c_str());
  }
  for (const char* ok : {"128x128", "1280x1280", "512x288", "768x448"}) {
    auto args = base_args();
    args.insert(args.end(), {"--video-size", ok});
    check(parse(args) == FlagParse::Ok,
          (std::string("video size accepted ") + ok).c_str());
  }
}

void test_bad_numeric_options() {
  for (const char* bad : {"0", "101", "-1", "x"}) {
    auto args = base_args();
    args.insert(args.end(), {"--video-steps", bad});
    check(parse(args) == FlagParse::Error,
          (std::string("bad video-steps ") + bad).c_str());
  }
  for (const char* bad : {"1.5", "-0.1", "nan", "x"}) {
    auto args = base_args();
    args.insert(args.end(), {"--teacache", bad});
    check(parse(args) == FlagParse::Error,
          (std::string("bad teacache ") + bad).c_str());
  }
  for (const char* bad : {"yes", "2"}) {
    auto args = base_args();
    args.insert(args.end(), {"--fp8", bad});
    check(parse(args) == FlagParse::Error,
          (std::string("bad fp8 ") + bad).c_str());
  }
}

void test_bad_names_and_reload_endpoints() {
  for (const char* bad : {"", "a/b", "a b"}) {
    auto args = base_args();
    if (std::string(bad).empty()) {
      args.insert(args.end(), {"--image-name", ""});
    } else {
      args.insert(args.end(), {"--image-name", bad});
    }
    check(parse(args) == FlagParse::Error,
          (std::string("bad image name '") + bad + "' rejected").c_str());
  }
  for (const char* bad : {"http://127.0.0.1:1", "tcp://0.0.0.0:9",
                          "ipc://relative"}) {
    auto args = base_args();
    args.insert(args.end(), {"--video-kernel-reload-endpoint", bad});
    check(parse(args) == FlagParse::Error,
          (std::string("bad reload endpoint ") + bad).c_str());
  }
}

void test_dit_gpus_flags() {
  // Shared parser contract used by the standalone --dit-gpus stages too.
  using umminfer::h3::parse_dit_gpus_csv;
  using umminfer::h3::parse_dit_gpus_flag;
  using umminfer::h3::validate_dit_gpus_shape;
  std::vector<int> ids;
  check(parse_dit_gpus_csv("0,1,2,3", &ids) && ids.size() == 4 &&
            ids[0] == 0 && ids[3] == 3,
        "csv 0,1,2,3 parsed");
  check(parse_dit_gpus_csv("7", &ids) && ids.size() == 1 && ids[0] == 7,
        "single id parsed");
  for (const char* bad : {"", "0,,1", "0,", ",0", "0, 1", "-1,0", "0,x",
                          "0;1", "0|1", "1..2"}) {
    check(!parse_dit_gpus_csv(bad, &ids),
          (std::string("malformed csv rejected: ") + bad).c_str());
  }
  std::string shape_err;
  check(validate_dit_gpus_shape({0}, &shape_err), "world 1 shape valid");
  check(validate_dit_gpus_shape({0, 1}, &shape_err), "world 2 shape valid");
  check(validate_dit_gpus_shape({0, 1, 2, 3}, &shape_err),
        "world 4 shape valid");
  check(!validate_dit_gpus_shape({0, 1, 2}, &shape_err),
        "world 3 rejected");
  check(!validate_dit_gpus_shape({0, 1, 2, 3, 4}, &shape_err),
        "world 5 rejected");
  check(!validate_dit_gpus_shape({0, 1, 1}, &shape_err),
        "duplicate ids rejected");
  bool threw = false;
  try {
    (void)parse_dit_gpus_flag("0,1,2", "--dit-gpus");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "parse_dit_gpus_flag throws on world 3");

  // Unified end-to-end flag parsing.
  for (const char* valid : {"0", "0,1", "0,1,2,3"}) {
    auto args = base_args();
    args.insert(args.end(), {"--image-dit-gpus", valid,
                             "--video-dit-gpus", valid});
    UnifiedConfig cfg;
    std::string error;
    check(parse(args, &cfg, &error) == FlagParse::Ok,
          (std::string("valid dit-gpus accepted: ") + valid + " " + error)
              .c_str());
    check(cfg.image_dit_gpus == valid && cfg.video_dit_gpus == valid,
          "dit-gpus strings stored");
  }
  for (const char* bad : {"0,1,2", "0,1,2,3,4", "0,0", "0,,1", "-1", "x",
                          "0, 1"}) {
    auto args = base_args();
    args.insert(args.end(), {"--image-dit-gpus", bad});
    check(parse(args) == FlagParse::Error,
          (std::string("bad --image-dit-gpus rejected: ") + bad).c_str());
    auto args2 = base_args();
    args2.insert(args2.end(), {"--video-dit-gpus", bad});
    check(parse(args2) == FlagParse::Error,
          (std::string("bad --video-dit-gpus rejected: ") + bad).c_str());
  }
}

void test_h3_media_inputs_shared_contract() {
  using umminfer::ProtocolError;
  using umminfer::Value;
  using umminfer::stage::VideoWork;
  using umminfer::stage::extract_h3_video_anchor;
  using umminfer::stage::parse_h3_ref_images;

  Value t2i(Value::Map{{"inputs", Value(Value::Map{{"prompt", Value("sky")}})}});
  check(parse_h3_ref_images(t2i).empty(), "T2I yields zero ref images");

  Value bin_edit(Value::Map{
      {"inputs",
       Value(Value::Map{{"prompt", Value("edit")},
                        {"image", Value::bin(std::string("PNG_BYTES"))}})}});
  auto refs = parse_h3_ref_images(bin_edit);
  check(refs.size() == 1 && refs[0] == "PNG_BYTES",
        "binary inputs.image parsed through envelope");

  Value arr_edit(Value::Map{
      {"images", Value(Value::Array{Value("aGVsbG8="), Value("d29ybGQ=")})}});
  auto refs2 = parse_h3_ref_images(arr_edit);
  check(refs2.size() == 2 && refs2[0] == "hello" && refs2[1] == "world",
        "base64 inputs.images array parsed");

  bool threw = false;
  try {
    Value bad(Value::Map{{"image", Value("")}});
    (void)parse_h3_ref_images(bad);
  } catch (const ProtocolError&) {
    threw = true;
  }
  check(threw, "empty inputs.image rejected fail-closed");

  Value vid_env(Value::Map{
      {"inputs",
       Value(Value::Map{{"anchor_explicit", Value(true)},
                        {"anchor_sha256", Value("deadbeef")}})}});
  VideoWork vw;
  vw.init_image_bytes = "FRAME0";
  auto prov = extract_h3_video_anchor(vid_env, vw);
  check(prov.anchor_explicit && prov.anchor_sha256 == "deadbeef" &&
            prov.first_frame_bytes == "FRAME0",
        "video anchor provenance extracted through envelope");

  bool anchor_threw = false;
  try {
    VideoWork empty_vw;
    (void)extract_h3_video_anchor(vid_env, empty_vw);
  } catch (const ProtocolError&) {
    anchor_threw = true;
  }
  check(anchor_threw, "explicit video anchor without bytes rejected fail-closed");

  using umminfer::stage::align_h3_video_dim;
  check(align_h3_video_dim(1280) == 1280 && align_h3_video_dim(720) == 704,
        "1280x720 snaps to 32-aligned 1280x704 for H3 video");
  check(align_h3_video_dim(512) == 512 && align_h3_video_dim(288) == 288,
        "32-aligned dimensions remain exact");
  check(align_h3_video_dim(96) == 128, "small dimensions clamp to H3 floor 128");
}

}  // namespace

int main() {
  test_valid_minimal_and_defaults();
  test_all_options();
  test_help_exits();
  test_missing_required_fail_closed();
  test_bad_kind_and_unknown_flag();
  test_bad_gpus();
  test_bad_sizes();
  test_bad_numeric_options();
  test_bad_names_and_reload_endpoints();
  test_dit_gpus_flags();
  test_h3_media_inputs_shared_contract();
  if (g_failures != 0) {
    std::printf("h3_unified_flag_test: %d FAILURE(S)\n", g_failures);
    return 1;
  }
  std::printf("h3_unified_flag_test: all checks passed\n");
  return 0;
}
