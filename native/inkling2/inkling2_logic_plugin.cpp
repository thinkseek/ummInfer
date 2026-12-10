// SPDX-License-Identifier: Apache-2.0
//
// Default built-in Inkling-2 stateless decode logic, also built as the
// standalone libinkling2_logic.so/.dylib exporting the same entry point.
// Pure CPU: no state/CUDA/allocation on the hot path. Build macros let the
// test compile distinct policy variants from this one source.
#include "inkling2_logic_plugin.hpp"
#ifndef UMM_LOGIC_REV
#define UMM_LOGIC_REV 1
#endif
#ifndef UMM_LOGIC_TAG
#define UMM_LOGIC_TAG "inkling2-logic-builtin-v1"
#endif
#ifndef UMM_LOGIC_STRICT
#define UMM_LOGIC_STRICT 0
#endif
#ifndef UMM_LOGIC_ABI
#define UMM_LOGIC_ABI kInklingLogicAbiVersion
#endif
namespace umminfer::inkling2 {
namespace {
uint32_t stop_reason_impl(const InklingLogicInput* in) {
  if (!in) return 0;
  if (in->eos_token_id != UINT32_MAX && in->token == in->eos_token_id)
    return kLogicStopEos;
  const uint32_t n = in->stop_count < kLogicMaxStopIds ? in->stop_count
                                                      : kLogicMaxStopIds;
  for (uint32_t i = 0; i < n; ++i)
    if (in->token == in->stop_ids[i]) return kLogicStopId;
  return 0;
}
// Standard policy hides only think delimiters; STRICT (test variant) also
// suppresses every token while the host reports thinking state.
uint32_t thinking_filter_impl(const InklingLogicInput* in) {
  if (!in) return 0;
  if (in->token == in->think_begin_id || in->token == in->think_end_id)
    return 1;
#if UMM_LOGIC_STRICT
  if (in->in_thinking) return 1;
#endif
  return 0;
}
// Greedy MTP commit: longest prefix with draft[k] == target[k].
uint32_t mtp_accept_len_impl(const InklingLogicInput* in) {
  if (!in || !in->draft_tokens || !in->target_tokens || !in->draft_n)
    return 0;
  const uint32_t n = in->draft_n < in->target_n ? in->draft_n : in->target_n;
  uint32_t k = 0;
  while (k < n && in->draft_tokens[k] == in->target_tokens[k]) ++k;
  return k;
}
void decode_step_impl(const InklingLogicInput* in, InklingLogicDecision* out) {
  if (!out) return;
  out->struct_size = sizeof(InklingLogicDecision);
  out->policy_revision = UMM_LOGIC_REV;
  out->accept_len = in ? mtp_accept_len_impl(in) : 0;
  if (!in) { out->action = kLogicContinue; out->stop_reason = 0; return; }
  const uint32_t reason = stop_reason_impl(in);
  if (reason) {
    out->action = reason == kLogicStopEos ? kLogicStopEos : kLogicStopId;
    out->stop_reason = reason;
    return;
  }
  if (thinking_filter_impl(in)) {
    out->action = kLogicFilterToken;
    out->stop_reason = 0;
    return;
  }
  out->action = kLogicContinue;
  out->stop_reason = 0;
}
const InklingLogicPluginV1 kPlugin = {
    UMM_LOGIC_ABI, sizeof(InklingLogicPluginV1), UMM_LOGIC_TAG,
    UMM_LOGIC_REV, {0, 0, 0}, stop_reason_impl, thinking_filter_impl,
    mtp_accept_len_impl, decode_step_impl};
}  // namespace
extern "C" UMM_LOGIC_EXPORT const InklingLogicPluginV1*
umm_inkling2_logic_plugin_v1() {
  return &kPlugin;
}
}  // namespace umminfer::inkling2
