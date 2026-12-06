// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/qwen_bpe_tokenizer.hpp"

namespace umminfer::qwen38 {

// Token ids come from tokenizer_config.json, so the shared engine works for
// any checkpoint that shares the Qwen2 byte-level BPE vocabulary.
using Qwen2BpeTokenizerSource = native_common::QwenBpeTokenizerSource;
using Qwen2BpeTokenizer = native_common::Qwen2BpeCore;

}  // namespace umminfer::qwen38
