// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "umminfer/pipeline/pipeline.hpp"

namespace umminfer {

struct ApiStageOptions {
  std::string base_url = "http://127.0.0.1:18080/v1";
  std::string model =
      "passthrough/accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast";
  std::string key_env;
  std::string reasoning_effort;
  std::string ctrl_endpoint;
  int max_visual_frames = 4;
  int http_timeout_ms = 60000;
};

// The compute closure owns the optional visual control listener.
CancellableComputeFn make_api_stage(ApiStageOptions options);

}  // namespace umminfer
