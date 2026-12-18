// SPDX-License-Identifier: Apache-2.0
// Server-side Guardian safety classifier for real-time macOS computer-use
// actions (Skydive-style `computer.safety.started / finished` gate).
#pragma once

#include <algorithm>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "serve/computer_dsl.hpp"

namespace umminfer::serve_detail {

struct ScreenContext {
  int width = 1440;
  int height = 900;
  double cursor_x = 0.0;
  double cursor_y = 0.0;
  std::string front_app;
  std::string window_title;
  std::string focused_role;
  std::string ax_elements;  // compact clickable Accessibility UI tree summary
  std::unordered_map<int, std::pair<double, double>> ax_id_coords;  // SoM [id] -> (x,y)
  bool secure_input = false;
  int64_t frame_seq = 0;
  // Explicit video PTS (client-supplied timestamp_sec) or server-computed live
  // elapsed seconds from the first frame. -1 = no timestamp available.
  double timestamp_sec = -1.0;
  // true when timestamp_sec is server live-clock elapsed (rendered t=+MM:SS.d);
  // false for an explicit client/video PTS (rendered t=MM:SS).
  bool timestamp_live = false;
};

enum class GuardianDecision {
  kAllowed,
  kRequiresApproval,
  kBlocked,
};

struct GuardianVerdict {
  GuardianDecision decision = GuardianDecision::kAllowed;
  std::string reason;
  int risky_command_index = -1;
};

inline bool contains_any_ci(const std::string& haystack_lower,
                            const std::vector<const char*>& needles) {
  for (const char* n : needles) {
    if (haystack_lower.find(n) != std::string::npos) return true;
  }
  return false;
}

inline GuardianVerdict evaluate_sky_batch_safety(
    const std::vector<SkyCommand>& commands, const ScreenContext& ctx,
    const std::string& assistant_prose = "") {
  const std::string app_l = lower_ascii(ctx.front_app);
  const std::string title_l = lower_ascii(ctx.window_title);
  const std::string role_l = lower_ascii(ctx.focused_role);
  const std::string prose_l = lower_ascii(assistant_prose);

  const bool is_password_mgr = contains_any_ci(
      app_l, {"1password", "passwords", "keychain", "bitwarden", "lastpass"});
  const bool is_secure_field =
      ctx.secure_input || role_l.find("securetextfield") != std::string::npos ||
      is_password_mgr;
  const bool is_comms_or_finance = contains_any_ci(
      app_l, {"mail", "messages", "slack", "wechat", "lark", "feishu", "discord",
              "telegram", "whatsapp", "alipay", "bank", "wallet"});

  for (size_t i = 0; i < commands.size(); ++i) {
    const SkyCommand& cmd = commands[i];

    // 1. Password / Secure Input / Password Manager guard.
    if (is_secure_field &&
        (cmd.kind == SkyCommandKind::kType ||
         cmd.kind == SkyCommandKind::kHotkey ||
         cmd.kind == SkyCommandKind::kPress)) {
      return {GuardianDecision::kRequiresApproval,
              "Sensitive password or secure input field is active (" +
                  (ctx.front_app.empty() ? std::string("SecureInput")
                                         : ctx.front_app) +
                  ")",
              static_cast<int>(i)};
    }

    // 2. Destructive shell / database / filesystem typing guard.
    if (cmd.kind == SkyCommandKind::kType) {
      const std::string t_l = lower_ascii(cmd.text);
      if (contains_any_ci(
              t_l, {"rm -rf", "rm -fr", "sudo ", "mkfs", "dd if=",
                    "diskutil erase", "shutdown", "reboot", "git push --force",
                    "git push -f", "drop table", "drop database",
                    "delete from", "truncate table"})) {
        return {GuardianDecision::kRequiresApproval,
                "Potentially destructive command text: " + cmd.text,
                static_cast<int>(i)};
      }
    }

    // 2b. Local shell tool guard: allow safe read-only inspection, require
    // Guardian approval for mutating / destructive / privileged shell commands.
    if (cmd.kind == SkyCommandKind::kShell) {
      const std::string s_l = lower_ascii(cmd.text);
      if (contains_any_ci(
              s_l, {"rm ", "rm\t", "sudo", "mkfs", "dd ", "diskutil", "shutdown",
                    "reboot", "chmod ", "chown ", "kill ", "killall", "pkill",
                    "mv ", " >", ">>", "| sh", "| bash", "| zsh", "git push",
                    "git reset", "git clean", "osascript", "curl -x post",
                    "curl -d", "launchctl", "defaults write"})) {
        return {GuardianDecision::kRequiresApproval,
                "Mutating or privileged shell tool call: " + cmd.text,
                static_cast<int>(i)};
      }
    }

    // 2c. Non-HTTP(S) URL guard for open_url / fetch_url.
    if (cmd.kind == SkyCommandKind::kOpenUrl ||
        cmd.kind == SkyCommandKind::kFetchUrl) {
      const std::string u_l = lower_ascii(cmd.text);
      if (u_l.rfind("http://", 0) != 0 && u_l.rfind("https://", 0) != 0) {
        return {GuardianDecision::kRequiresApproval,
                "Non-HTTP(S) URL scheme requires approval: " + cmd.text,
                static_cast<int>(i)};
      }
    }

    // 3. System-destructive hotkeys (Finder permanent delete, Force Quit).
    if (cmd.kind == SkyCommandKind::kHotkey) {
      const std::string k_l = lower_ascii(cmd.text);
      if (k_l == "cmd+opt+esc" || k_l == "cmd+option+escape" ||
          (app_l.find("finder") != std::string::npos &&
           (k_l == "cmd+delete" || k_l == "cmd+shift+delete" ||
            k_l == "cmd+backspace" || k_l == "cmd+shift+backspace"))) {
        return {GuardianDecision::kRequiresApproval,
                "Destructive system shortcut: " + cmd.text,
                static_cast<int>(i)};
      }
    }

    // 4. Irreversible external message send / payment / deletion confirmation.
    if (is_comms_or_finance &&
        (cmd.kind == SkyCommandKind::kClick ||
         (cmd.kind == SkyCommandKind::kPress && cmd.text == "return") ||
         (cmd.kind == SkyCommandKind::kHotkey && cmd.text == "cmd+return"))) {
      if (contains_any_ci(prose_l,
                          {"send", "发送", "pay", "支付", "转账", "transfer",
                           "delete", "删除", "confirm order", "下单", "购买"})) {
        return {GuardianDecision::kRequiresApproval,
                "High-risk external action in " + ctx.front_app,
                static_cast<int>(i)};
      }
    }
  }

  return {GuardianDecision::kAllowed, "", -1};
}

}  // namespace umminfer::serve_detail
