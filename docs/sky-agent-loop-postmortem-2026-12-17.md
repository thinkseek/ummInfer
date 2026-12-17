# Sky Real-Time Computer-Use Agent Loop Postmortem & Architectural Upgrade (`realtime-504795179-5`)

**Date:** 2026-12-17  
**Session Analyzed:** `realtime-504795179-5` (Hopper 7× H20 cluster + macOS native `ummmlx.app`)  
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
