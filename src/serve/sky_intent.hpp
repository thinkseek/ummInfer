// SPDX-License-Identifier: Apache-2.0
// Pure, zero-dependency Sky utterance intent classification, visual Q&A vs
// computer-use goal disambiguation, stop/pivot detection, and served model
// capability resolution. Extracted from `realtime_api.cpp` so all heuristics
// have one strongly-typed source of truth and are directly unit-testable.
#pragma once

#include <cctype>
#include <string>
#include <string_view>
#include <vector>

#include "computer_dsl.hpp"

namespace umminfer::serve_detail {

// Single source of truth for model-family defaults used by RealtimeApi and
// OpenAI HTTP handlers so `model` vs `served_model_name` never silently drift.
struct ServedModelProfile {
  std::string canonical_hint;
  bool is_deepseek_v41 = false;
  bool is_inkling2 = false;
  int default_visual_budget_tokens = 16384;
  std::string ctrl_socket_basename;
};

inline ServedModelProfile resolve_served_model_profile(
    std::string_view model, std::string_view served_model_name) {
  ServedModelProfile prof;
  prof.canonical_hint =
      !served_model_name.empty() ? std::string(served_model_name)
                                 : std::string(model);
  const std::string combined =
      lower_ascii(std::string(served_model_name) + " " + std::string(model));
  if (combined.find("deepseek") != std::string::npos ||
      combined.find("dsv41") != std::string::npos ||
      combined.find("dsv4") != std::string::npos) {
    prof.is_deepseek_v41 = true;
    prof.default_visual_budget_tokens = 131072;
    prof.ctrl_socket_basename = "dsv41-ctrl";
  } else if (combined.find("inkling") != std::string::npos ||
             combined.find("tinker") != std::string::npos) {
    prof.is_inkling2 = true;
    prof.default_visual_budget_tokens = 24576;
    prof.ctrl_socket_basename = "inkling2-ctrl";
  }
  return prof;
}

inline bool sky_contains_ascii_word(std::string_view hay_lower,
                                    std::string_view word_lower) {
  if (word_lower.empty() || hay_lower.size() < word_lower.size()) return false;
  size_t pos = 0;
  while ((pos = hay_lower.find(word_lower, pos)) != std::string_view::npos) {
    const bool left_ok =
        (pos == 0 ||
         !std::isalnum(static_cast<unsigned char>(hay_lower[pos - 1])));
    const size_t end = pos + word_lower.size();
    const bool right_ok =
        (end == hay_lower.size() ||
         !std::isalnum(static_cast<unsigned char>(hay_lower[end])));
    if (left_ok && right_ok) return true;
    pos += 1;
  }
  return false;
}

inline bool sky_wants_no_tools(std::string_view text) {
  const std::string low = lower_ascii(text);
  return text.find("不要调用工具") != std::string_view::npos ||
         text.find("别调用工具") != std::string_view::npos ||
         text.find("不用调用工具") != std::string_view::npos ||
         text.find("只回答") != std::string_view::npos ||
         low.find("do not call") != std::string::npos ||
         low.find("don't call") != std::string::npos ||
         low.find("no tool") != std::string::npos;
}

inline bool sky_is_question_utterance(std::string_view raw) {
  const std::string s = trim_ascii(raw);
  if (s.empty()) return false;
  if (s.find('?') != std::string::npos || s.find("？") != std::string::npos) {
    return true;
  }
  static const char* kZhQ[] = {
      "什么", "啥", "干嘛", "干什么", "为什么", "为啥", "在哪", "哪里", "哪儿",
      "是谁", "谁画", "多少", "几个", "怎么", "怎样", "如何", "像不像", "像吗",
      "对吗", "好吗", "吗", "你能看见", "你觉得", "画得怎么样", "画的好吗",
      "看得见", "看得到", "讲一下", "解释一下", "介绍一下", "总结一下"};
  for (const char* q : kZhQ) {
    if (s.find(q) != std::string::npos) return true;
  }
  const std::string low = lower_ascii(s);
  static const char* kEnQWords[] = {
      "what", "why", "how", "who", "where", "when", "which", "explain",
      "describe", "summarize"};
  for (const char* q : kEnQWords) {
    if (sky_contains_ascii_word(low, q)) return true;
  }
  static const char* kEnQPrefixes[] = {
      "is ", "are ", "does ", "do ", "can you see", "can you read",
      "can you tell", "can you explain", "tell me ", "what's ", "who's ",
      "where's "};
  for (const char* p : kEnQPrefixes) {
    if (low.rfind(p, 0) == 0) return true;
  }
  return false;
}

enum class SkySafetyVoiceDecision { kNone, kAllow, kDeny };

// Classifies a short spoken/typed utterance when a Guardian safety
// confirmation card (`pending_safety_check_id`) is awaiting user approval.
inline SkySafetyVoiceDecision sky_classify_safety_decision(
    std::string_view raw) {
  std::string s = trim_ascii(raw);
  // Strip trailing Chinese/ASCII punctuation (。！？.,!)
  while (!s.empty()) {
    const unsigned char last = static_cast<unsigned char>(s.back());
    if (last == '.' || last == '!' || last == '?' || last == ',' ||
        last == ' ' || last == '\n' || last == '\r') {
      s.pop_back();
      continue;
    }
    if (s.size() >= 3) {
      const std::string_view tail(s.data() + s.size() - 3, 3);
      if (tail == "。" || tail == "！" || tail == "？" || tail == "，" ||
          tail == "、") {
        s.resize(s.size() - 3);
        continue;
      }
    }
    break;
  }
  if (s.empty() || s.size() > 48) return SkySafetyVoiceDecision::kNone;
  const std::string low = lower_ascii(s);

  // Deny phrases first so "不允许"/"不同意"/"不要继续" NEVER match allow!
  static const char* kDenySub[] = {
      "不允许", "不同意", "不确认", "不可以", "不行", "不要", "别", "取消",
      "拒绝", "算了", "拦截", "禁止", "停止", "停下", "不执行", "不放行"};
  for (const char* p : kDenySub) {
    if (s.find(p) != std::string::npos) return SkySafetyVoiceDecision::kDeny;
  }
  static const char* kDenyEn[] = {
      "no", "nope", "cancel", "deny", "reject", "block", "stop", "abort",
      "don't", "do not", "never"};
  for (const char* w : kDenyEn) {
    if (sky_contains_ascii_word(low, w)) return SkySafetyVoiceDecision::kDeny;
  }

  static const char* kAllowSub[] = {
      "允许", "同意", "确认", "确定", "可以", "放行", "准许", "批准",
      "好的", "好吧", "行吧", "继续执行", "继续吧", "继续", "执行", "没问题"};
  for (const char* p : kAllowSub) {
    if (s.find(p) != std::string::npos) return SkySafetyVoiceDecision::kAllow;
  }
  if (s == "好" || s == "行" || s == "嗯" || s == "对" || s == "是") {
    return SkySafetyVoiceDecision::kAllow;
  }
  static const char* kAllowEn[] = {
      "yes", "yeah", "yep", "allow", "approve", "approved", "confirm",
      "ok", "okay", "proceed", "continue", "go ahead", "do it", "sure"};
  for (const char* w : kAllowEn) {
    if (sky_contains_ascii_word(low, w)) return SkySafetyVoiceDecision::kAllow;
  }
  return SkySafetyVoiceDecision::kNone;
}

inline bool sky_is_continuation_utterance(std::string_view raw) {
  const std::string s = trim_ascii(raw);
  const std::string low = lower_ascii(s);
  if (low == "continue" || low == "go on" || low == "keep going" ||
      low == "next" || low == "resume") {
    return true;
  }
  static const char* kCont[] = {
      "继续", "继续呀", "继续啊", "继续吧", "接着做", "接着画", "继续画",
      "往下走", "继续操作", "接着来"};
  for (const char* p : kCont) {
    if (s == p || (s.size() <= 18 && s.find(p) != std::string::npos)) {
      return true;
    }
  }
  return false;
}

// High-precision stop detector for streaming Partial-ASR previews (~150 ms):
// triggers immediate sub-200ms halt ONLY on unambiguous explicit stops with
// zero negation, zero question intent, and zero pivot follow-up verb.
inline bool sky_is_early_preview_stop_command(std::string_view raw) {
  const std::string s = trim_ascii(raw);
  if (s.empty() || s.size() > 36) return false;
  if (sky_is_question_utterance(s)) return false;
  const std::string low = lower_ascii(s);
  static const char* kNegations[] = {
      "不要停", "别停", "不停", "don't stop", "don’t stop",
      "dont stop", "do not stop", "keep going"};
  for (const char* neg : kNegations) {
    if (s.find(neg) != std::string::npos ||
        low.find(neg) != std::string::npos) {
      return false;
    }
  }
  static const char* kPivotFollowup[] = {
      "把", "打开", "关掉", "关闭", "换", "搞个", "帮我", "重录",
      "重新", "再打开", "切到", "切回", "搜索", "改画", "改成", "画个",
      "open ", "close ", "switch ", "instead", "search ", "draw "};
  for (const char* pf : kPivotFollowup) {
    if (s.find(pf) != std::string::npos ||
        low.find(pf) != std::string::npos) {
      return false;
    }
  }
  static const char* kHardZhStops[] = {
      "停下", "停一下", "停下来", "停一停", "停止", "先停", "停手", "打住",
      "别动", "不要动", "别画了", "不要画了", "别点了", "不要点了",
      "别关了", "不要关了", "别玩了", "不要玩了", "不玩了", "取消", "暂停"};
  if (s == "停" || s == "停！" || s == "停。" || s == "停!") return true;
  for (const char* kw : kHardZhStops) {
    if (s.find(kw) != std::string::npos) return true;
  }
  static const char* kHardEnStops[] = {"stop", "cancel", "halt", "abort", "freeze"};
  for (const char* kw : kHardEnStops) {
    if (sky_contains_ascii_word(low, kw)) return true;
  }
  return false;
}

inline bool sky_is_explicit_stop_command(std::string_view raw) {
  const std::string s = trim_ascii(raw);
  if (s.empty()) return false;
  // Pure questions (e.g. "这个停车场叫什么？", "为什么视频暂停了？",
  // "这下可以了吗？") must NEVER be hijacked into an abort/stop response.
  if (sky_is_question_utterance(s)) return false;
  const std::string low = lower_ascii(s);
  static const char* kNegations[] = {
      "不要停", "别停", "不停", "don't stop", "don’t stop",
      "dont stop", "do not stop", "keep going"};
  for (const char* neg : kNegations) {
    if (s.find(neg) != std::string::npos ||
        low.find(neg) != std::string::npos) {
      return false;
    }
  }
  // If the utterance combines a stop/abandon phrase WITH a new concrete action
  // imperative (e.g. "停止吧不要玩儿了把那个多余的 tab 都关掉"), treat it as a
  // TASK PIVOT rather than a full halt so Sky switches immediately.
  static const char* kPivotFollowup[] = {
      "把", "打开", "关掉", "关闭", "换", "搞个", "帮我", "重录",
      "重新", "再打开", "切到", "切回", "搜索", "改画", "改成", "画个", "画一",
      "open ", "close ", "switch ", "instead", "search ", "draw "};
  const bool has_followup_action = [&]() {
    for (const char* pf : kPivotFollowup) {
      if (s.find(pf) != std::string::npos ||
          low.find(pf) != std::string::npos) {
        return true;
      }
    }
    return false;
  }();
  if (s == "停" || s == "停！" || s == "停。" || s == "停!") return true;
  // Note: intentionally exclude bare substring "停" here so nouns like
  // "停车场" / "停留" never falsely trigger stop.
  static const char* kZhStops[] = {
      "停下", "停一下", "停下来", "停一停", "停止", "先停", "停手", "打住",
      "别画了", "不要画了", "别乱画", "别动", "不要动", "别点了", "不要点了",
      "别关了", "不要关了", "别玩了", "不要玩了", "不玩了", "别操作了",
      "暂停", "取消", "不要操作", "结束吧"};
  for (const char* kw : kZhStops) {
    if (s == kw) return true;
    if (!has_followup_action && s.size() <= 48 &&
        s.find(kw) != std::string::npos) {
      return true;
    }
  }
  static const char* kCasualStops[] = {
      "行了", "好了", "够了", "可以了", "不用了", "算了", "ok了", "ok 了",
      "行了行了", "好了好了"};
  if (!has_followup_action && s.size() <= 30) {
    for (const char* kw : kCasualStops) {
      if (s == kw || low == kw ||
          s.find(kw) != std::string::npos ||
          low.find(kw) != std::string::npos) {
        return true;
      }
    }
  }
  static const char* kEnStops[] = {
      "stop", "pause", "cancel", "halt", "abort", "freeze", "never mind"};
  for (const char* kw : kEnStops) {
    const std::string_view k(kw);
    if (low == k) return true;
    if (!has_followup_action && low.size() <= 40 &&
        sky_contains_ascii_word(low, k)) {
      return true;
    }
  }
  return false;
}

inline std::string sky_join_live_utterances(
    const std::vector<std::string>& items) {
  std::string out;
  for (const std::string& u : items) {
    if (u.empty()) continue;
    if (!out.empty()) out += "；";
    out += u;
  }
  return out;
}

inline bool sky_looks_like_action_goal(std::string_view text) {
  if (sky_wants_no_tools(text)) return false;
  const std::string s = trim_ascii(text);
  if (s.empty()) return false;
  const std::string low = lower_ascii(s);

  // Explicit action imperatives that remain action tasks even if phrased
  // politely with a trailing question mark (e.g. "帮我打开浏览器好吗？").
  const bool has_explicit_imperative =
      s.find("帮我") != std::string::npos ||
      s.find("请打开") != std::string::npos ||
      s.find("请点") != std::string::npos ||
      s.find("请关") != std::string::npos ||
      s.find("重新画") != std::string::npos ||
      s.find("重画") != std::string::npos ||
      s.find("画一个") != std::string::npos ||
      s.find("画个") != std::string::npos ||
      s.find("点一下") != std::string::npos ||
      s.find("搜一下") != std::string::npos ||
      s.find("切到") != std::string::npos ||
      s.find("切回") != std::string::npos ||
      low.rfind("open ", 0) == 0 ||
      low.rfind("click ", 0) == 0 ||
      low.rfind("draw ", 0) == 0 ||
      low.rfind("search ", 0) == 0 ||
      low.rfind("scroll ", 0) == 0 ||
      low.rfind("launch ", 0) == 0 ||
      low.rfind("navigate ", 0) == 0 ||
      low.rfind("please open ", 0) == 0 ||
      low.rfind("please click ", 0) == 0 ||
      low.rfind("please draw ", 0) == 0 ||
      low.rfind("please search ", 0) == 0;

  // Pure visual understanding / VQA questions (e.g. "What type of chart is
  // this?", "What does the open dialog say?", "这幅画是谁画的？",
  // "为什么这个按钮是打开的？", "这个界面怎么修改字体？") must NOT be
  // forced into computer-use action nudges unless paired with an explicit
  // imperative above.
  if (!has_explicit_imperative && sky_is_question_utterance(s)) {
    return false;
  }

  static const char* kZhActionKw[] = {
      "打开", "画一个", "画个", "重画", "点击", "点一下", "搜索", "搜一下",
      "查一下", "查找", "填色", "上色", "修改", "改一下", "输入", "填入",
      "填写", "滚动", "切换", "关闭", "关掉", "新建", "运行", "执行", "帮我",
      "找一个", "找个", "继续"};
  for (const char* kw : kZhActionKw) {
    if (s.find(kw) != std::string::npos) return true;
  }
  static const char* kEnActionWords[] = {
      "open", "click", "draw", "sketch", "search", "type", "fill",
      "scroll", "launch", "run", "navigate", "press", "drag", "select"};
  for (const char* kw : kEnActionWords) {
    if (sky_contains_ascii_word(low, kw)) return true;
  }
  return false;
}

inline bool sky_live_input_pivots_task(std::string_view live_msg) {
  const std::string s = trim_ascii(live_msg);
  if (s.empty()) return false;
  // Pure live questions (e.g. "为什么不要点那个？", "怎么改字体？") should be
  // answered inline WITHOUT wiping executed_steps or abandoning the active goal.
  if (sky_is_question_utterance(s) && !sky_looks_like_action_goal(s)) {
    return false;
  }
  const std::string low = lower_ascii(s);
  static const char* kZhPivot[] = {
      "不要", "别", "停止", "算了", "不玩了", "不登录", "换", "再打开", "打开",
      "搞个", "关掉", "退出", "切回", "切到", "清空", "重新", "重画", "改"};
  for (const char* kw : kZhPivot) {
    if (s.find(kw) != std::string::npos) return true;
  }
  return sky_contains_ascii_word(low, "clear") ||
         sky_contains_ascii_word(low, "instead") ||
         low.find("switch to") != std::string::npos ||
         low.find("open ") != std::string::npos ||
         low.find("draw ") != std::string::npos;
}

inline bool sky_looks_like_unexecuted_action_promise(std::string_view reply) {
  const std::string low = lower_ascii(reply);
  static const char* kStandbyAckKw[] = {
      "不动", "停下", "停手", "保持不动", "不操作", "已暂停", "已停止",
      "等你", "有需要", "随时叫我", "你继续", "i won't touch", "i'll stay still",
      "i will stay", "standing by", "paused"};
  for (const char* ack : kStandbyAckKw) {
    if (low.find(ack) != std::string::npos ||
        reply.find(ack) != std::string_view::npos) {
      return false;
    }
  }
  static const char* kPromiseKw[] = {
      "我来帮你", "我先帮你", "我先打开", "我来打开", "我来点", "我先点",
      "我来画", "我先画", "我来搜索", "接下来我", "好的，我来", "好的,我来",
      "好的，我先", "好的,我先", "好的，我马上", "好的,我马上",
      "马上帮你", "现在帮你", "我帮你", "继续画", "继续操作",
      "i will ", "i'll ", "let me ", "next, i"};
  for (const char* kw : kPromiseKw) {
    if (low.find(kw) != std::string::npos ||
        reply.find(kw) != std::string_view::npos) {
      return true;
    }
  }
  return false;
}

// Single source of truth for animation-masked repeat streak limits:
// animated game profiles (rts/reflex) in async mode use 3 (4th identical click);
// desktop/workspace/general profiles use 5 (6th identical click, preserving
// W150.11 while preventing false freezes on routine 2-4 click pagination).
inline int sky_same_action_limit(std::string_view skill_profile,
                                 bool async_tools) {
  const bool animated_game =
      (skill_profile == "rts" || skill_profile == "reflex");
  return (animated_game && async_tools) ? 3 : 5;
}

inline int sky_no_change_think_limit(std::string_view skill_profile,
                                     bool async_tools) {
  const bool animated_game =
      (skill_profile == "rts" || skill_profile == "reflex");
  return (!animated_game && async_tools) ? 2 : 1;
}

}  // namespace umminfer::serve_detail
