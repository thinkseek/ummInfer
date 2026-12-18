# Sky Real-Time Computer-Use Agent Loop Postmortem & Architectural Upgrade (`realtime-504795179-5`)

**Date:** 2026-12-17  
**Session Analyzed:** `realtime-504795179-5` (Multi-GPU Hopper SM90 cluster + macOS native `ummmlx.app`)  
**Models:** `FireRedASR2-LLM` (GPU 1) · `Fish ATD + CAM++` (GPU 2) · `Inkling-2-Mini` TP=4 + `DFlash2` + `--effort 0.25` (GPUs 3–6)

---

## 1. Observed Live Failure Timeline (`realtime-504795179-5`)

1. **Turns 1–7 (`req-20..req-25`) worked normally**:
   - User asked Sky to open Chrome and find a drawing website.
   - Sky executed `open_app Google Chrome`, `done`, `web_search 画图网站`, `open_url https://www.figma.com`, `wait 3000`.
   - Speed: `190–279 tok/s`, `thinking_tokens=20..168`, `visible_tokens=24..44`.
2. **Turns 9, 10, 11, 12, 22, 23 (`req-28..req-31`, etc.) — "又卡死了 / 没反应"**:
   - ASR (`FireRedASR2-LLM`) transcribed every utterance cleanly in `63–124 ms` (`"给你画画儿看一下"`, `"你随便找一个小工具的那种"`, `"网页的画图网站"`, `"又卡死了..."`).
   - Yet EVERY ONE of those 6 turns logged in `inkling2.log`:
     ```text
     inkling2 visual_shared live_inject sid=realtime-504795179-5 frames=26..90 live_injected=2..7 cur_tokens=8192/8192 vision_ms=13.4 prefill_ms=340
     inkling2 visual_shared query sid=realtime-504795179-5 cached_visual_kv=8192 ... visible_tokens=1 thinking_tokens=0 mtp_rounds=1 mtp_acc=0 decode_tok_s=5.25
     ```
   - The client received only `"\n"` (1 whitespace token), zero tools, and appeared completely frozen/silent.
3. **Turns 25–35 (`req-41..req-52`) — "完全不会自己调用工具往下走，光说没有反应"**:
   - User said `"不是你打开chrome找一个画画网站画一个画"`.
   - Sky ran `open_app Google Chrome` → `open_url https://excalidraw.com` → `click 13,88` (Chrome top-left window button!).
   - Immediately after `click 13,88`, turns `29..35` ALL terminated after `10–12 visible_tokens` with **ZERO `sky_cmds`**, even when the user repeatedly said `"继续"`, `"继续"`, `"继续呀"`, `"你怎么不工具调用了"`.
4. **Background Frame Flood (`seq=1..167`)**:
   - Even while idle on a static desktop/browser window, `SkyScreenCapture` blasted **167 frames** (~1 frame every 0.7 s), triggering **193 KV compactions** and evicting **84,701 tokens**, pinning `umm-native-stage-inkling2` at ~309% CPU nonstop.

---

## 2. Five Interlocking Root Causes Proved from Logs & Source

| # | Root Cause | Forensic Evidence | Exact Code Location |
|---|---|---|---|
| **1** | **Premature `<\|end_message\|>` abort killed multi-block responses & native tool calls** | In Inkling-2-Mini's native grammar (`chat_template.jinja`), `<\|end_message\|>` (ID `200010`) ends ONE content block (`<\|content_text\|>`), NOT the turn (`<\|content_model_end_sampling\|>`, ID `200006`). Aborting on the first `<\|end_message\|>` chopped every turn right after 10–12 prose tokens before any follow-up tool block could be generated. | `native/stage_cli/inkling2_stage.cpp` (`if (id == tok_end_msg && !visible_ids.empty()) return false;`) |
| **2** | **Ad-hoc `<sky_cmd>` line DSL instead of Inkling-2-Mini's native JSON tool protocol** | `/data01/models/Inkling-2-Mini/chat_template.jinja` ships first-class multimodal tool calling (`<\|message_system\|>tool_declare<\|content_xml\|>...`, `<\|content_invoke_tool_json\|>`, and multimodal `<\|message_tool\|>` with `<\|content_image\|>`). Our hand-rolled `<sky_cmd>` parser silently dropped commands on parentheses (`click(x,y)`), spaces, Chinese commas, bullets, or JSON, leaving `cmds.empty()` and killing the loop with zero error feedback. | `src/serve/computer_dsl.hpp`, `native/stage_cli/inkling2_stage.cpp` |
| **3** | **Stale `pending_live_frame_` ambushing step 0 + passive frame flood** | `SkyScreenCapture` triggered on a single 8×9 tile (`maxTileMAD >= 5.0` — blinking cursor/spinner) every 0.7 s and never paused during `Thinking…`/`Executing`. Worse, `prefill_for_visual_query` and `stream_visual_append_frame` never cleared leftover `pending_live_frame_` entries from earlier turns, so stale frames ambushed the next query at `decode_steps == 0` over bare `<\|message_model\|>`, collapsing turns to `visible_tokens=1, thinking_tokens=0`. | `native/inkling2/engine.cu`, `src/serve/realtime_api.cpp`, `clients/ummmlx/Sources/ummmlx/SkyScreenCapture.swift` |
| **4** | **No mature Agent Loop state machine or self-healing recovery** | Saying `"继续"` overwrote `last_user_goal = "继续"`, erasing the actual goal (`"打开Chrome找画图网站画一个画"`). When the model emitted action-promise prose without calling a tool or produced a parse error, the server immediately ended the turn with `response.completed` and dropped the loop. | `src/serve/realtime_api.cpp` |
| **5** | **Web DOM Accessibility blind spot + no visual coordinate reference + fixed 1.1 s post-action sleep** | `collectVisibleAxElements` stopped at `depth < 4` and never set `AXEnhancedUserInterface = true` on Chrome/Chromium, hiding all web toolbar/page buttons and exposing only window traffic lights like `(13, 88)`. Screenshots had no logical coordinate reference for `<canvas>` drawing, and `runCommandBatch` blindly slept `1100 ms` even for read-only `web_search` or fast-rendering tabs. | `clients/ummmlx/Sources/ummmlx/SkyScreenCapture.swift`, `SkyLiveController.swift`, `SkyDesktopExecutor.swift` |

---

## 3. Architectural Fixes Applied (Wave 141)

1. **CUDA Engine (`native/inkling2/engine.cu`)**:
   - Added `clear_pending_live_frame(session_id)` called on every `stream_visual_append_frame` and `prefill_for_visual_query` (both single-GPU and `FullTpCluster`) so stale queued frames can never ambush a new turn.
   - Guarded mid-decode `live_inject` with `res.decode_steps >= 1` and skipped injecting broken empty `<|message_model|><|end_message|>` headers.
   - Fixed `commit_visual_turn_end` to forward `kEosId` (`<|content_model_end_sampling|>`) cleanly when generation stops at EOS instead of appending a stray `<|end_message|>`.
2. **Model-Native Structured Tool Calling (`src/serve/computer_dsl.hpp` + `native/stage_cli/inkling2_stage.cpp`)**:
   - Added `sky_native_tool_specs_json()` declaring all 13 desktop tools (`open_app`, `open_url`, `click`, `drag`, `draw_strokes`, `type_text`, `hotkey`, `press_key`, `scroll`, `wait`, `web_search`, `annotate`, `finish_task`) via Inkling-2-Mini's native `<|message_system|>tool_declare<|content_xml|>...<|end_message|>` prefix (permanently pinned in `VisualSharedKvController`'s `prefix_tokens`).
   - Replaced the brittle `tok_end_msg` abort with a full Inkling-2-Mini native channel state machine (`kModelHeader` / `kThinking` / `kText` / `kToolJson` / `kToolText`), stopping cleanly at `<|content_model_end_sampling|>` (`kEosId`) so multi-block prose + parallel tool calls complete seamlessly.
   - Added native multimodal `role="tool"` rendering (`<|message_tool|><name><|content_image|>` + `<|content_text|>`) and hardened fallback parsing for `<sky_cmd>`, `<tool_call>`, `click(x,y)`, Chinese commas, and explicit `<sky_cmd_error>` reporting.
3. **Self-Healing Full-Duplex Agent Loop (`src/serve/realtime_api.cpp`)**:
   - Passive watcher frames (`"passive": true`) are buffered during active generation and never hijack mid-decode; explicit live video/alert frames still inject mid-decode in real time.
   - Preserved `last_user_goal` + `executed_steps_summary` across continuation utterances (`"继续"`, `"continue"`, etc.).
   - Added automatic self-healing loop nudges (up to 2 per goal) on tool parse errors or mid-task prose-only stalls, plus structured `sky_turn` / `sky_nudge` logging on every turn.
4. **Sniper Coordinate Grounding + Zero Idle Frame Flood + Fast Pipelined Observation (`clients/ummmlx/Sources/ummmlx/*`)**:
   - Enabled `AXEnhancedUserInterface = true` once per external browser PID, deepened AX BFS to `depth < 9` (`maxVisited = 420`), filtered out tiny top-left window traffic lights, and stamped unobtrusive top/left logical coordinate ruler ticks onto the VLM JPEG copy (< 0.5 ms).
   - Required `changedTiles >= 3 && maxTileMAD >= 10.0` (or `globalMAD >= 2.8` or app/window switch) plus `2.0 s` passive cooldown and active-turn pausing to eliminate idle frame spam completely.
   - Replaced the fixed `1100 ms` post-action sleep with adaptive early-settle polling (~95 ms for click/drag/type, ~220–380 ms early return for `open_app`/`open_url`, and `< 5 ms` zero-capture return for read-only `web_search`).

---

## 4. Wave 142 Forensic Follow-Up (`realtime-507338050-13`, 9.7-Minute Live Stress Session)

A 9.7-minute live desktop drawing & browsing session (`realtime-507338050-13`, 67 VLM turns, 58 tool batches) surfaced seven additional production execution gaps, all resolved and regression-locked:

| # | Live Failure Observed | Proven Root Cause | Fix Applied |
|---|---|---|---|
| **1** | **"搜桃搜成针" (`%E6%A5%A8` = `楨`) & Japanese search hits** | `open_url` used `URL(string:)` which rejected raw UTF-8 URLs, forcing the model to hand-write `%E6%A5%A8` (`楨`) instead of `%E6%A1%83` (`桃`); `web_search` used `.urlQueryAllowed` (leaving `&`/`+` unescaped) and Bing News-only feeds without `mkt=zh-CN`. | Added UTF-8 `SkyDesktopExecutor.normalizeHTTPURL` (zero double-encoding), switched `web_search` to `URLComponents` + `URLQueryItem` prioritizing `bing.com/search?format=rss&mkt=zh-CN&setlang=zh-hans&cc=CN` for CJK queries, and added raw UTF-8 URL law to system prompt. |
| **2** | **Drawing failed on Excalidraw (swallowed clicks & selection boxes)** | `click`/`drag`/`executePolylineDrag`/`scroll` never called `ensureExternalAppFocused()`, so macOS Chrome swallowed `leftMouseDown` for window activation; Excalidraw resets Pencil (`7`) to Selection (`1`) after 1 stroke; `draw_strokes` truncated at 16 segments; `Cmd+V` clipboard restored too early (`160 ms`). | Enforced `ensureExternalAppFocused()` + `mouseEventDeltaX/Y` + pressure on all mouse events; expanded `draw_strokes` to 64 segments with atomic `focus_point`, `clear_first`, and `reselect_key='7'` (plus idempotent Excalidraw tool-7 reselect); increased clipboard restore settle to `340 ms`. |
| **3** | **Visual hallucination ("画好了 / 能看见" on blank canvas)** | `computer.command.results` always reported `ok: true` with zero pixel-change verification. | Added `128×72` fine luma before-vs-after `SkyActionVisualDiff` (`screen_changed`, `changed_cells`, `pixel_diff_mad`) in `SkyScreenCapture`/`SkyLiveController`; `realtime_api.cpp` injects `visual_warning` whenever `screen_changed=false` on desktop actions. |
| **4** | **`speech_started` mid-thinking leak & cold-start ZMQ timeout** | `SkyLiveController` sent non-passive frames on `speech_started`, `live_s` omitted leading `<\|end_message\|>` before live frame injection, and `LiveVisualCtrlClient` timed out at `3000 ms` on cold first-frame prefill. | Marked `speech_started` frame sync `passive: true` (skipped while thinking/acting), prepended `<\|end_message\|>` to `live_s`, and raised `LiveVisualCtrlClient` `ZMQ_RCVTIMEO` to `12000 ms`. |
| **5** | **Multi-step prefill bloat (`1,039` tok / `614 ms`) & `max_steps=12` wall** | 16 individual `drag` result entries + 768 B `AX=[...]` bloated every tool turn; `sky_looks_like_action_goal` misclassified Q&A questions containing `"画"` (`"你能看见你画的东西吗"`). | Coalesced consecutive identical tool results in `handle_computer_results` (cutting tool prefill from `614 ms → 75–137 ms`), deduplicated & capped `AX` to 18 items / 360 chars, raised default `max_steps` to `24`, added pure-question guard, and upgraded `default_sky_system_prompt` with full English Scale Landmarks & Skill Playbooks. |

### 20-Case Complex Stress Suite Verification (`benchmarks/sky_agent_20case_suite.py`)

Verified **20 / 20 PASS** in `150.1 s` against live multi-GPU Hopper SM90 (`inkling2-native`, TP=4 DFlash2, `407–495 tok/s`, `over_base_max=0`):
- **Drawing & Anti-Hallucination (`01`, `02`, `07`)**: Excalidraw peach in 3 steps (`8.0 s`, 28 segments, `open_count=1`, `dark_px=2385`), zero hallucination on `screen_changed=false` blank canvas with full retry recovery (`7.9 s`), and symmetric 3-box architecture flowchart in 1 composite `draw_strokes` call (`6.8 s`, `span_x=1020 px`, `dark_px=4377`).
- **UTF-8 / Search / Forms / Special Chars (`03`, `04`, `05`, `06`)**: Exact `https://zh.wikipedia.org/wiki/桃` (zero `%E6%A5%A8`), 3-product parallel `web_search` with exact `7999 + 8999 + 1899 = 18897` (`4.5 s`), 6/6 AX form fill with Submit held (`5.7 s`), exact `"桃子 & 苹果 (2026新款) #热销"` + Return (`3.4 s`).
- **Agent Loop Resilience, Safety & Long-Horizon 8K Streaming (`08`–`20`)**: Tool error pivot, 5-step browser research, `"继续"` goal continuation, stubborn-window escape, Guardian `1Password` deny + `rm -rf` allow, 30× passive frame flood (0 leaks), 40-frame / 10-turn / 34-compaction 8K memory (`10/10` recall, `over_base_max=0`), mid-decode red alert at 8K ceiling (`RED-9942`), visual barge-in (`CYAN-7718`), physical interrupt reset, Chrome→Notes summary, 10/10 Q&A vs Action discrimination, and full-stack Voice ASR + CAM++ voiceprint → 25-command Excalidraw drawing (`10.2 s`).
