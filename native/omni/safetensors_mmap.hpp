// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/safetensors_mmap.hpp"

namespace umminfer::omni {

using OmniTensorInfo = native_common::MmapTensorInfo;
using ShardedSafetensors = native_common::ShardedSafetensors;

}  // namespace umminfer::omni
