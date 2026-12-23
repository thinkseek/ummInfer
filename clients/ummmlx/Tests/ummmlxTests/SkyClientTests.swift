// SPDX-License-Identifier: Apache-2.0
// Unit tests for ummInfer Sky native macOS computer-use wire & executor helpers.

import CoreGraphics
import Foundation
import Testing
@testable import ummmlx

@Suite("SkyLiveTests")
struct SkyLiveTests {
    @Test("Build /v1/realtime WebSocket URL maps HTTP ports cleanly")
    func buildWebSocketURL() {
        let u1 = SkyRealtimeWire.buildWebSocketURL(
            baseEndpoint: "http://127.0.0.1:30002",
            model: "qwen3-unified"
        )
        #expect(u1?.absoluteString == "ws://127.0.0.1:30001/v1/realtime?intent=transcription&model=qwen3-unified")

        let u2 = SkyRealtimeWire.buildWebSocketURL(
            baseEndpoint: "http://127.0.0.1:43500",
            model: "omni"
        )
        #expect(u2?.absoluteString == "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=omni")

        let u3 = SkyRealtimeWire.buildWebSocketURL(
            baseEndpoint: "http://127.0.0.1:43510/v1",
            model: "inkling2-native"
        )
        #expect(u3?.absoluteString == "ws://127.0.0.1:43511/v1/realtime?intent=transcription&model=inkling2-native")

        let uProd = SkyRealtimeWire.buildWebSocketURL(
            baseEndpoint: "https://sky.example.com/v1",
            model: "deepseek-v41-native"
        )
        #expect(uProd?.absoluteString == "wss://sky.example.com/v1/realtime?intent=transcription&model=deepseek-v41-native")
    }

    @Test("Session update sets text-only audio_output=null and computer_use visual_shared budget")
    func encodeSessionUpdateTextOnly() throws {
        let raw = try SkyRealtimeWire.encodeSessionUpdate(
            screenWidth: 1728,
            screenHeight: 1117,
            visualBudgetTokens: 4096,
            maxSteps: 8
        )
        let obj = try #require(
            JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any]
        )
        #expect(obj["type"] as? String == "session.update")
        let sess = try #require(obj["session"] as? [String: Any])
        #expect(sess["audio_output"] is NSNull)
        let cu = try #require(sess["computer_use"] as? [String: Any])
        #expect(cu["enabled"] as? Bool == true)
        #expect(cu["visual_budget_tokens"] as? Int == 4096)
        #expect(cu["screen_width"] as? Int == 1728)
        #expect(cu["screen_height"] as? Int == 1117)
    }

    @Test("Parse typed Sky commands and macOS virtual keycodes")
    func parseSkyCommandsAndKeycodes() {
        let click = SkyParsedCommand.parse(from: [
            "kind": "click",
            "raw": "click 640,360 balanced",
            "x": 640.0,
            "y": 360.0,
            "speed": "balanced",
        ])
        #expect(click?.kind == "click")
        #expect(click?.x == 640.0)
        #expect(click?.y == 360.0)

        let annot = SkyParsedCommand.parse(from: [
            "kind": "annotate",
            "raw": "annotate circle 400,200,24 Target",
            "shape": "circle",
            "x": 400.0,
            "y": 200.0,
            "radius": 24.0,
            "label": "Target",
        ])
        #expect(annot?.shape == "circle")
        #expect(annot?.label == "Target")

        #expect(SkyDesktopExecutor.virtualKeyCode(for: "return") != nil)
        #expect(SkyDesktopExecutor.virtualKeyCode(for: "escape") != nil)
        #expect(SkyDesktopExecutor.virtualKeyCode(for: "space") != nil)
        #expect(SkyDesktopExecutor.virtualKeyCode(for: "a") != nil)
    }

    @Test("Visual memory HUD summary formats PR #1 over_base_max=0")
    func memoryHUDSummary() {
        let hud = SkyVisualMemoryHUD(
            framesIngested: 14,
            curTokens: 3920,
            budgetTokens: 4096,
            compactions: 3,
            evictedTokens: 1280,
            overBaseMax: 0
        )
        #expect(hud.compactSummary.contains("visual_shared: 14f"))
        #expect(hud.compactSummary.contains("3920/4096 tok"))
        #expect(hud.compactSummary.contains("over=0"))
    }

    @Test("Full-duplex session update enables voice playback_ack alongside computer_use")
    func encodeSessionUpdateFullDuplex() throws {
        let raw = try SkyRealtimeWire.encodeSessionUpdate(
            screenWidth: 1440,
            screenHeight: 900,
            visualBudgetTokens: 4096,
            maxSteps: 8,
            audioOutputVoice: "vivian"
        )
        let obj = try #require(
            JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any]
        )
        let sess = try #require(obj["session"] as? [String: Any])
        let audio = try #require(sess["audio_output"] as? [String: Any])
        #expect(audio["voice"] as? String == "vivian")
        #expect(audio["playback_ack"] as? Bool == true)
        let cu = try #require(sess["computer_use"] as? [String: Any])
        #expect(cu["enabled"] as? Bool == true)
    }

    @Test("Screen frame wire payload includes Accessibility AX elements summary")
    func encodeScreenFrameIncludesAxElements() throws {
        let frame = SkyScreenFrame(
            jpegData: Data([0xFF, 0xD8, 0xFF]),
            logicalWidth: 1440,
            logicalHeight: 900,
            cursorX: 500,
            cursorY: 300,
            frontApp: "Safari",
            windowTitle: "Docs",
            focusedRole: "AXTextField",
            axElements: "Button \"Settings\" (120,45); TextField \"Search\" (410,92)",
            secureInput: false,
            frameSeq: 7
        )
        let raw = try SkyRealtimeWire.encodeScreenFrame(frame)
        let obj = try #require(
            JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any]
        )
        #expect(obj["type"] as? String == "input_screen_frame")
        #expect(obj["ax_elements"] as? String == "Button \"Settings\" (120,45); TextField \"Search\" (410,92)")
    }

    @Test func parsesToolCallingVerbsAndExtractsSearchResults() throws {
        let ws = try #require(SkyParsedCommand.parse(from: [
            "kind": "web_search",
            "raw": "web_search 春节 三亚 机票",
            "query": "春节 三亚 机票",
        ]))
        #expect(ws.kind == "web_search")
        #expect(ws.query == "春节 三亚 机票")

        let ou = try #require(SkyParsedCommand.parse(from: [
            "kind": "open_url",
            "raw": "open_url https://flights.ctrip.com",
            "url": "https://flights.ctrip.com",
        ]))
        #expect(ou.url == "https://flights.ctrip.com")

        let sh = try #require(SkyParsedCommand.parse(from: [
            "kind": "shell",
            "raw": "shell date",
            "command": "date",
        ]))
        #expect(sh.command == "date")

        let sampleHTML = """
        <div><h3><a href="https://example.com/1">三亚春节机票价格查询</a></h3><p>往返约 1800 元起</p></div>
        <div><h3>扫码下载百度App</h3></div>
        """
        let extracted = SkyDesktopExecutor.extractSearchResults(fromHTML: sampleHTML, limit: 5)
        #expect(extracted.count == 1)
        #expect(extracted[0].title == "三亚春节机票价格查询")
        #expect(extracted[0].snippet.contains("1800"))

        let modelsURL = try #require(SkyRealtimeWire.buildModelsURL(baseEndpoint: "http://127.0.0.1:30000/v1"))
        #expect(modelsURL.absoluteString == "http://127.0.0.1:30000/v1/models")
    }

    @Test("Speaker enrollment wire payload encodes PCM16 base64 and null clear cleanly")
    func encodeSpeakerEnrollPayload() throws {
        let pcm = Data([0x01, 0x02, 0x03, 0x04])
        let enrollRaw = try SkyRealtimeWire.encodeSpeakerEnroll(pcm16Data: pcm, threshold: 0.52)
        let enrollObj = try #require(
            JSONSerialization.jsonObject(with: Data(enrollRaw.utf8)) as? [String: Any]
        )
        #expect(enrollObj["type"] as? String == "input_audio_buffer.enroll_speaker")
        #expect(enrollObj["audio"] as? String == pcm.base64EncodedString())
        #expect((enrollObj["threshold"] as? NSNumber)?.doubleValue == 0.52)

        let clearRaw = try SkyRealtimeWire.encodeSpeakerEnroll(pcm16Data: nil)
        let clearObj = try #require(
            JSONSerialization.jsonObject(with: Data(clearRaw.utf8)) as? [String: Any]
        )
        #expect(clearObj["type"] as? String == "input_audio_buffer.enroll_speaker")
        #expect(clearObj["audio"] is NSNull)
    }

    @Test("Default visual window is 16K and localized tile diff detects subtle screen edits")
    func sixteenKWindowAndTileDiffAndAppAliases() throws {
        let raw = try SkyRealtimeWire.encodeSessionUpdate(screenWidth: 2560, screenHeight: 1440)
        let obj = try #require(JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any])
        let sess = try #require(obj["session"] as? [String: Any])
        #expect(sess["max_new_tokens"] as? Int == 1024)
        let cu = try #require(sess["computer_use"] as? [String: Any])
        #expect(cu["visual_budget_tokens"] as? Int == 16384)
        #expect(cu["max_steps"] as? Int == 1000)

        let rawLong = try SkyRealtimeWire.encodeSessionUpdate(
            screenWidth: 2560,
            screenHeight: 1440,
            maxSteps: 5000,
            history: [
                ["role": "user", "content": "用傅里叶画一只唐老鸭"],
                ["role": "assistant", "content": "好的，先打开 Excalidraw"],
            ]
        )
        let longObj = try #require(JSONSerialization.jsonObject(with: Data(rawLong.utf8)) as? [String: Any])
        let longSess = try #require(longObj["session"] as? [String: Any])
        let longCU = try #require(longSess["computer_use"] as? [String: Any])
        #expect(longCU["max_steps"] as? Int == 5000)
        let hist = try #require(longCU["history"] as? [[String: String]])
        #expect(hist.count == 2 && hist[0]["role"] == "user")

        let hud = SkyVisualMemoryHUD(framesIngested: 22, curTokens: 15850, budgetTokens: 16384, compactions: 4, overBaseMax: 0)
        #expect(hud.compactSummary.contains("15850/16K tok"))

        // Explicit 8192 still renders the legacy "8K" label.
        let hud8K = SkyVisualMemoryHUD(framesIngested: 22, curTokens: 7850, budgetTokens: 8192, compactions: 4, overBaseMax: 0)
        #expect(hud8K.compactSummary.contains("7850/8K tok"))

        // Explicit 1M renders "1M".
        let hud1M = SkyVisualMemoryHUD(framesIngested: 100, curTokens: 1_000_000, budgetTokens: 1_048_576, overBaseMax: 0)
        #expect(hud1M.compactSummary.contains("1000000/1M tok"))

        // Modify only ONE 8x9 tile out of 32 tiles (simulates a blinking cursor
        // or loading spinner) -> changedTiles == 1 (< 3), so passive watcher
        // does NOT flood frames!
        let a = [UInt8](repeating: 40, count: 64 * 36)
        var bSingle = a
        for y in 0..<9 {
            for x in 0..<8 {
                bSingle[y * 64 + x] = 70
            }
        }
        let s1 = SkyScreenCapture.lumaChangeStats(a, bSingle)
        #expect(s1.globalMAD < 1.4)
        #expect(s1.maxTileMAD >= 29.9)
        #expect(s1.changedTiles == 1)

        // Modify THREE 8x9 tiles (simulates a real dialog, form edit, or canvas stroke)
        // -> changedTiles == 3 (>= 3) & maxTileMAD >= 10.0, triggering immediately!
        var bMulti = bSingle
        for tile in 1..<3 {
            let x0 = tile * 8
            for y in 0..<9 {
                for x in x0..<(x0 + 8) {
                    bMulti[y * 64 + x] = 85
                }
            }
        }
        let s3 = SkyScreenCapture.lumaChangeStats(a, bMulti)
        #expect(s3.changedTiles == 3)
        #expect(s3.maxTileMAD >= 44.9)

        // Verify passive watcher flag wire encoding & normalized/clamped coords!
        let dummyFrame = SkyScreenFrame(
            jpegData: Data([0xFF, 0xD8, 0xFF]),
            logicalWidth: 2560,
            logicalHeight: 1440,
            cursorX: 100,
            cursorY: 100,
            frontApp: "Google Chrome",
            windowTitle: "Excalidraw",
            focusedRole: "",
            axElements: "",
            secureInput: false,
            frameSeq: 12
        )
        let passiveRaw = try SkyRealtimeWire.encodeScreenFrame(dummyFrame, passive: true)
        let passiveObj = try #require(JSONSerialization.jsonObject(with: Data(passiveRaw.utf8)) as? [String: Any])
        #expect(passiveObj["passive"] as? Bool == true)

        let pNorm = SkyDesktopExecutor.resolveLogicalPoint(x: 0.5, y: 0.5, screenWidth: 2560, screenHeight: 1440)
        #expect(abs(pNorm.x - 1280.0) < 0.5)
        #expect(abs(pNorm.y - 720.0) < 0.5)
        let pClamp = SkyDesktopExecutor.resolveLogicalPoint(x: 9999, y: -20, screenWidth: 2560, screenHeight: 1440)
        #expect(pClamp.x == 2559.0)
        #expect(pClamp.y == 0.0)

        #expect(SkyDesktopExecutor.resolveAppName("文本编辑") == "TextEdit")
        #expect(SkyDesktopExecutor.resolveAppName("备忘录") == "Notes")
        #expect(SkyDesktopExecutor.resolveAppName("终端") == "Terminal")
        #expect(SkyDesktopExecutor.resolveAppName("Chrome") == "Google Chrome")
        #expect(SkyDesktopExecutor.virtualKeyCode(for: "f5") != nil)
        #expect(SkyDesktopExecutor.virtualKeyCode(for: "home") != nil)
        #expect(cu["max_steps"] as? Int == 1000)
    }

    @Test("UTF-8 URL normalization, RFC-3986 search encoding, and 128x72 action pixel-diff verification")
    func utf8UrlNormalizationAndActionPixelDiff() throws {
        // Raw Chinese UTF-8 URL must encode cleanly to %E6%A1%83 ("桃"), never fail or garble!
        let zhURL = try #require(SkyDesktopExecutor.normalizeHTTPURL("https://zh.wikipedia.org/wiki/桃"))
        #expect(zhURL.absoluteString == "https://zh.wikipedia.org/wiki/%E6%A1%83")

        // Already-encoded URL must NOT double-encode (%25E6)!
        let preEnc = try #require(SkyDesktopExecutor.normalizeHTTPURL("https://zh.wikipedia.org/wiki/%E6%A1%83"))
        #expect(preEnc.absoluteString == "https://zh.wikipedia.org/wiki/%E6%A1%83")

        // Mixed spaces + Chinese + query parameters
        let searchURL = try #require(SkyDesktopExecutor.normalizeHTTPURL("https://www.google.com/search?q=桃子 图片&hl=zh-CN"))
        #expect(searchURL.absoluteString.contains("%E6%A1%83%E5%AD%90%20%E5%9B%BE%E7%89%87"))
        #expect(searchURL.absoluteString.contains("&hl=zh-CN"))

        // Reject non-HTTP(S) schemes
        #expect(SkyDesktopExecutor.normalizeHTTPURL("javascript:alert(1)") == nil)
        #expect(SkyDesktopExecutor.normalizeHTTPURL("file:///etc/passwd") == nil)

        // Search feed builder prioritizes general Bing Web RSS with zh-CN locale for CJK and escapes &, + safely
        let feeds = SkyDesktopExecutor.buildSearchFeedURLs(query: "桃子 & 苹果+价格")
        #expect(feeds.count >= 2)
        #expect(feeds[0].host == "www.bing.com")
        #expect(feeds[0].path == "/search")
        #expect(feeds[0].absoluteString.contains("%E6%A1%83%E5%AD%90"))
        #expect(feeds[0].absoluteString.contains("%26"))
        #expect(feeds[0].absoluteString.contains("mkt=zh-CN"))
        #expect(feeds[0].absoluteString.contains("setlang=zh-hans"))

        // Action pixel-diff verification on 128x72 fine grid:
        // 1) Cursor-only shift (3 cells) -> screenChanged == false
        let blankFine = [UInt8](repeating: 250, count: 128 * 72)
        let blankCoarse = [UInt8](repeating: 250, count: 64 * 36)
        var cursorOnly = blankFine
        cursorOnly[10 * 128 + 10] = 20
        cursorOnly[10 * 128 + 11] = 20
        cursorOnly[50 * 128 + 60] = 20
        let dCursor = SkyScreenCapture.evaluateActionVisualDiff(
            beforeFine: blankFine, afterFine: cursorOnly,
            beforeCoarse: blankCoarse, afterCoarse: blankCoarse,
            beforeApp: "Google Chrome", afterApp: "Google Chrome",
            beforeTitle: "Excalidraw", afterTitle: "Excalidraw"
        )
        #expect(dCursor.screenChanged == false)
        #expect(dCursor.changedCells == 3)

        // 2) Thin pencil stroke across 18 fine cells -> screenChanged == true!
        var withStroke = blankFine
        for x in 40..<58 {
            withStroke[30 * 128 + x] = 220  // delta = 30 >= 6
        }
        let dStroke = SkyScreenCapture.evaluateActionVisualDiff(
            beforeFine: blankFine, afterFine: withStroke,
            beforeCoarse: blankCoarse, afterCoarse: blankCoarse,
            beforeApp: "Google Chrome", afterApp: "Google Chrome",
            beforeTitle: "Excalidraw", afterTitle: "Excalidraw"
        )
        #expect(dStroke.screenChanged == true)
        #expect(dStroke.changedCells == 18)

        // 3) Window title switch alone -> screenChanged == true!
        let dTitle = SkyScreenCapture.evaluateActionVisualDiff(
            beforeFine: blankFine, afterFine: blankFine,
            beforeCoarse: blankCoarse, afterCoarse: blankCoarse,
            beforeApp: "Google Chrome", afterApp: "Google Chrome",
            beforeTitle: "New Tab", afterTitle: "Excalidraw"
        )
        #expect(dTitle.screenChanged == true)
        #expect(dTitle.windowTitleChanged == true)

        // Nested server error object unwrapping (`{"error":{"code":...,"message":...}}`)
        let nestedErr: [String: Any] = ["type": "error", "error": ["code": "request_error", "message": "realtime message exceeds 1 MiB"]]
        #expect(SkyRealtimeWire.extractServerErrorMessage(from: nestedErr) == "realtime message exceeds 1 MiB")
        let strErr: [String: Any] = ["type": "response.failed", "error": "stage timeout"]
        #expect(SkyRealtimeWire.extractServerErrorMessage(from: strErr) == "stage timeout")
        #expect(SkyDesktopExecutor.virtualKeyCode(for: "del") != nil)
        #expect(SkyDesktopExecutor.virtualKeyCode(for: "bksp") != nil)
        #expect(SkyDesktopExecutor.virtualKeyCode(for: "nonexistent_key_xyz") == nil)
    }

    @Test("Set-of-Mark AX formatting cap and Grounding HUD renders grid, badges, and crosshair")
    func somAxFormattingAndGroundingHUD() throws {
        // 1. Format 30 Chinese AX elements under a tight 260-byte cap: must never
        //    slice mid-entry or mid-UTF-8 and must preserve `[id]` ordering.
        let boxes = (1...30).map { i in
            SkyAxElement(
                id: i,
                role: "Chk",
                label: "工具按钮\(i)",
                rect: CGRect(x: 1100 + i * 42, y: 132, width: 36, height: 36)
            )
        }
        let formatted = SkyScreenCapture.formatAxElements(boxes, maxBytes: 260)
        #expect(formatted.utf8.count <= 260)
        #expect(formatted.hasPrefix("[1] Chk \"工具按钮1\" (1160,150)"))
        #expect(formatted.hasSuffix(")"))

        // 2. Render 1280x720 Grounding HUD with dense horizontal SoM badges +
        //    magenta last-click crosshair on a white synthetic canvas.
        let w = 1280
        let h = 720
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = try #require(CGContext(
            data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        let blank = try #require(ctx.makeImage())

        let hud = try #require(SkyScreenCapture.overlayGroundingHUD(
            blank,
            logicalWidth: 2560,
            logicalHeight: 1440,
            axBoxes: Array(boxes.prefix(8)),
            lastClickPoint: CGPoint(x: 1358, y: 150)
        ))
        #expect(hud.width == 1280)
        #expect(hud.height == 720)
        // Verify non-white overlay pixels were drawn (grid + badges + crosshair).
        let dp = try #require(hud.dataProvider?.data)
        let bytes = CFDataGetBytePtr(dp)
        var nonWhite = 0
        for idx in stride(from: 0, to: w * h * 4, by: 4) {
            if bytes?[idx] != 255 || bytes?[idx + 1] != 255 || bytes?[idx + 2] != 255 {
                nonWhite += 1
            }
        }
        #expect(nonWhite > 4000)
    }

    @Test("Human guard ignores WindowServer follow-ups near AI synthetic drag tip, compactCommandSummary & reasoning_effort")
    func humanGuardSyncMotionAndCompactSummary() throws {
        // 1. SyncMotionState: AI warps/drags from (1120,495) -> (1430,470); untagged
        //    WindowServer follow-up at (1431,471) MUST be ignored, while a real human
        //    grab to (300,300) MUST NOT be ignored!
        let sync = SkyHumanPriorityGuard.SyncMotionState()
        sync.recordSynthetic(at: CGPoint(x: 1120, y: 495), uptime: 100.0)
        sync.recordSynthetic(at: CGPoint(x: 1430, y: 470), uptime: 100.05)
        #expect(sync.shouldIgnoreUntaggedMouseMove(at: CGPoint(x: 1431.2, y: 470.8), uptime: 100.06) == true)
        #expect(sync.shouldIgnoreUntaggedMouseMove(at: CGPoint(x: 1455, y: 490), uptime: 100.50) == true)
        #expect(sync.shouldIgnoreUntaggedMouseMove(at: CGPoint(x: 300, y: 300), uptime: 100.08) == false)

        // 2. Compact 130-segment drawing batch summary (no 4 KB raw drag wall).
        var cmds: [SkyParsedCommand] = [
            SkyParsedCommand.parse(from: ["kind": "click", "raw": "click 1280,720", "x": 1280, "y": 720])!,
            SkyParsedCommand.parse(from: ["kind": "hotkey", "raw": "hotkey cmd+a", "keys": "cmd+a"])!,
            SkyParsedCommand.parse(from: ["kind": "press", "raw": "press delete", "key": "delete"])!,
        ]
        for _ in 0..<5 {
            cmds.append(SkyParsedCommand.parse(from: ["kind": "press", "raw": "press 7", "key": "7"])!)
            for s in 0..<24 {
                cmds.append(SkyParsedCommand.parse(from: [
                    "kind": "drag", "raw": "drag \(100+s),200->\(105+s),205",
                    "x": 100 + s, "y": 200, "x2": 105 + s, "y2": 205,
                ])!)
            }
        }
        let summary = SkyLiveController.compactCommandSummary(cmds)
        #expect(summary.contains("click 1280,720"))
        #expect(summary.contains("5 条曲线"))
        #expect(summary.contains("120 段"))
        #expect(summary.count < 120)

        // 3. Default session.update sets reasoning_effort="none" (zero thinking guillotine).
        let upd = try SkyRealtimeWire.encodeSessionUpdate(screenWidth: 2560, screenHeight: 1440)
        let obj = try #require(JSONSerialization.jsonObject(with: Data(upd.utf8)) as? [String: Any])
        let sess = try #require(obj["session"] as? [String: Any])
        let cu = try #require(sess["computer_use"] as? [String: Any])
        #expect(cu["reasoning_effort"] as? String == "none")
        #expect(cu["max_steps"] as? Int == 1000)
    }

    @Test("Streamed response.thinking.delta attaches to assistant turn and auto-collapses on text/completed")
    @MainActor
    func thinkingDeltaStreamingAndAutoCollapse() throws {
        let suiteName = "dev.umminfer.tests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let sky = SkyLiveController(userDefaults: defaults, persistenceEnabled: false)

        // 1. Stream thinking deltas (both `delta` and `text` schema keys) for resp_1.
        let t1 = try SkyRealtimeWire.encodeJSON([
            "type": "response.thinking.delta",
            "response_id": "resp_1",
            "delta": "先看屏幕右上角",
        ])
        let t2 = try SkyRealtimeWire.encodeJSON([
            "type": "response.thinking.delta",
            "response_id": "resp_1",
            "text": "，确认窗口焦点。",
        ])
        sky.handleServerJSON(t1)
        sky.handleServerJSON(t2)

        #expect(sky.isThinking == true)
        #expect(sky.activeThinkingPreview.contains("确认窗口焦点"))
        #expect(sky.logs.count == 1)
        #expect(sky.logs[0].role == .assistant)
        #expect(sky.logs[0].thinking == "先看屏幕右上角，确认窗口焦点。")
        #expect(sky.logs[0].isThinkingActive == true)
        #expect(sky.logs[0].text.isEmpty)

        // 2. First answer delta attaches to the SAME assistant entry and collapses thinking.
        let ans = try SkyRealtimeWire.encodeJSON([
            "type": "response.text.delta",
            "response_id": "resp_1",
            "text": "已经帮你看清楚了。",
        ])
        sky.handleServerJSON(ans)
        #expect(sky.logs.count == 1)
        #expect(sky.isThinking == false)
        #expect(sky.activeThinkingPreview.isEmpty)
        #expect(sky.logs[0].isThinkingActive == false)
        #expect(sky.logs[0].thinking == "先看屏幕右上角，确认窗口焦点。")
        #expect(sky.logs[0].text == "已经帮你看清楚了。")

        // 3. Thinking-only turn auto-collapses on response.completed cleanly.
        let tOnly = try SkyRealtimeWire.encodeJSON([
            "type": "response.thinking.delta",
            "response_id": "resp_2",
            "delta": "准备点击按钮",
        ])
        sky.handleServerJSON(tOnly)
        #expect(sky.logs.count == 2)
        #expect(sky.logs[1].isThinkingActive == true)
        #expect(sky.isThinking == true)

        let done = try SkyRealtimeWire.encodeJSON([
            "type": "response.completed",
            "response_id": "resp_2",
        ])
        sky.handleServerJSON(done)
        #expect(sky.isThinking == false)
        #expect(sky.logs[1].isThinkingActive == false)
        #expect(sky.logs[1].text.isEmpty)
        #expect(sky.logs[1].thinking == "准备点击按钮")
    }

    @Test("autoResumeLongTasks defaults to false and checkpoints only persist during multi-step tool loops and clear on terminal events")
    @MainActor
    func autoResumeDefaultAndCheckpointLifecycle() throws {
        let suiteName = "dev.umminfer.tests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let sky = SkyLiveController(userDefaults: defaults, persistenceEnabled: false)
        #expect(sky.autoResumeLongTasks == false)
        #expect(sky.activeCheckpointSnapshot == nil)

        // Ordinary voice final prompt must NOT persist a checkpoint!
        let finalSeg = try SkyRealtimeWire.encodeJSON([
            "type": "transcription.segment",
            "text": "打开浏览器查天气",
            "is_final": true,
        ])
        sky.handleServerJSON(finalSeg)
        #expect(sky.activeCheckpointSnapshot == nil)

        // When a multi-step tool loop starts (computer.commands without done), checkpoint activates.
        let cmdBatch = try SkyRealtimeWire.encodeJSON([
            "type": "computer.commands",
            "batch_id": "batch_001",
            "has_done": false,
            "commands": [
                ["kind": "wait", "raw": "wait 10", "ms": 10],
            ],
        ])
        sky.handleServerJSON(cmdBatch)
        #expect(sky.activeCheckpointSnapshot?.active == true)
        #expect(sky.activeCheckpointSnapshot?.goal == "打开浏览器查天气")
        #expect(sky.activeCheckpointSnapshot?.totalSteps == 1)

        // Duplicate batch_id must be ignored (no double execution or step increment).
        let logsBeforeDup = sky.logs.count
        sky.handleServerJSON(cmdBatch)
        #expect(sky.logs.count == logsBeforeDup)
        #expect(sky.activeCheckpointSnapshot?.totalSteps == 1)

        // Terminal computer.status clears checkpoint.
        let termStatus = try SkyRealtimeWire.encodeJSON([
            "type": "computer.status",
            "phase": "stopped_after_retries",
            "detail": "重试已达上限",
        ])
        sky.handleServerJSON(termStatus)
        #expect(sky.activeCheckpointSnapshot == nil)

        // Re-arm checkpoint via new batch, then verify response.completed clears it when idle.
        let cmdBatch2 = try SkyRealtimeWire.encodeJSON([
            "type": "computer.commands",
            "batch_id": "batch_002",
            "has_done": false,
            "commands": [
                ["kind": "wait", "raw": "wait 10", "ms": 10],
            ],
        ])
        sky.handleServerJSON(cmdBatch2)
        #expect(sky.activeCheckpointSnapshot?.active == true)
        sky.isExecutingActions = false
        let respDone = try SkyRealtimeWire.encodeJSON([
            "type": "response.completed",
            "response_id": "resp_done",
        ])
        sky.handleServerJSON(respDone)
        #expect(sky.activeCheckpointSnapshot == nil)

        // Interrupt bumps turnGeneration and clears checkpoint.
        let genBefore = sky.currentTurnGeneration
        sky.isActive = true
        sky.triggerHumanInterrupt(reason: "test_stop")
        #expect(sky.currentTurnGeneration > genBefore)
        #expect(sky.activeCheckpointSnapshot == nil)

        // Verify remaining terminal events (safety denied, error, duplicate_action_loop_guard, computer.interrupted) clear checkpoints.
        for (idx, termEvent) in [
            ["type": "computer.safety.finished", "outcome": "denied"],
            ["type": "error", "error": "backend timeout"],
            ["type": "computer.step_limit_reached", "reason": "duplicate_action_loop_guard", "steps": 6],
            ["type": "computer.interrupted"],
        ].enumerated() {
            let batch = try SkyRealtimeWire.encodeJSON([
                "type": "computer.commands",
                "batch_id": "batch_term_\(idx)",
                "has_done": false,
                "commands": [["kind": "wait", "raw": "wait 5", "ms": 5]],
            ])
            sky.handleServerJSON(batch)
            #expect(sky.activeCheckpointSnapshot?.active == true)
            let term = try SkyRealtimeWire.encodeJSON(termEvent)
            sky.handleServerJSON(term)
            #expect(sky.activeCheckpointSnapshot == nil)
        }

        // Cleanup any background task created by test batch.
        sky.stop()
    }

    @Test("Voice indicator tracks speech_started, partial captions without log spam, isFinal commit, and speech_stopped")
    @MainActor
    func voiceIndicatorAndCaptionStateMachine() throws {
        let suiteName = "dev.umminfer.tests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let sky = SkyLiveController(userDefaults: defaults, persistenceEnabled: false)
        sky.isMicEnabled = true

        // 1. Acoustic energy above threshold activates isHearingSound.
        #expect(sky.isHearingSound == false)
        sky.handleMicLevel(0.12)
        #expect(sky.isHearingSound == true)

        // 2. Server VAD speech_started marks isUserSpeaking + isHearingSound.
        let started = try SkyRealtimeWire.encodeJSON([
            "type": "input_audio_buffer.speech_started",
        ])
        sky.handleServerJSON(started)
        #expect(sky.isUserSpeaking == true)
        #expect(sky.isHearingSound == true)

        // 3. Non-final transcription updates livePartialCaption WITHOUT adding draft bubbles to logs.
        let partial1 = try SkyRealtimeWire.encodeJSON([
            "type": "transcription.segment",
            "text": "帮我打开",
            "is_final": false,
        ])
        let partial2 = try SkyRealtimeWire.encodeJSON([
            "type": "transcription.segment",
            "text": "帮我打开备忘录",
            "is_final": false,
        ])
        sky.handleServerJSON(partial1)
        #expect(sky.livePartialCaption == "帮我打开")
        #expect(sky.logs.isEmpty)
        sky.handleServerJSON(partial2)
        #expect(sky.livePartialCaption == "帮我打开备忘录")
        #expect(sky.logs.isEmpty)

        // 4. speech_stopped clears isUserSpeaking cleanly.
        let stopped = try SkyRealtimeWire.encodeJSON([
            "type": "input_audio_buffer.speech_stopped",
        ])
        sky.handleServerJSON(stopped)
        #expect(sky.isUserSpeaking == false)

        // 5. Final transcription clears livePartialCaption and appends a single crisp user entry.
        sky.micLevel = 0.0
        let finalSeg = try SkyRealtimeWire.encodeJSON([
            "type": "transcription.segment",
            "text": "帮我打开备忘录",
            "is_final": true,
        ])
        sky.handleServerJSON(finalSeg)
        #expect(sky.livePartialCaption.isEmpty)
        #expect(sky.isHearingSound == false)
        #expect(sky.logs.count == 1)
        #expect(sky.logs[0].role == .user)
        #expect(sky.logs[0].text == "帮我打开备忘录")
    }

    @Test("Full-duplex speech_started non_interrupting and live_input_queued preserve execution and checkpoint")
    @MainActor
    func fullDuplexNonInterruptingSpeechAndLiveInputQueued() throws {
        let suiteName = "dev.umminfer.tests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let sky = SkyLiveController(userDefaults: defaults, persistenceEnabled: false)
        sky.isActive = true
        sky.isMicEnabled = true

        // Arm an active multi-step execution batch with checkpoint.
        let initialGoal = try SkyRealtimeWire.encodeJSON([
            "type": "transcription.segment",
            "text": "画一只小猫",
            "is_final": true,
        ])
        sky.handleServerJSON(initialGoal)
        let batch = try SkyRealtimeWire.encodeJSON([
            "type": "computer.commands",
            "batch_id": "batch_fd_1",
            "has_done": false,
            "commands": [["kind": "wait", "raw": "wait 250", "ms": 250]],
        ])
        sky.handleServerJSON(batch)
        #expect(sky.isExecutingActions == true)
        #expect(sky.isBusy == true)
        #expect(sky.activeCheckpointSnapshot?.active == true)
        let genBefore = sky.currentTurnGeneration
        let statusBefore = sky.status

        // 1. Non-interrupting speech_started MUST light up voice UI without aborting execution.
        let speechStarted = try SkyRealtimeWire.encodeJSON([
            "type": "input_audio_buffer.speech_started",
            "non_interrupting": true,
        ])
        sky.handleServerJSON(speechStarted)
        #expect(sky.isUserSpeaking == true)
        #expect(sky.isHearingSound == true)
        #expect(sky.isExecutingActions == true)
        #expect(sky.status == statusBefore)
        #expect(sky.currentTurnGeneration == genBefore)
        #expect(sky.activeCheckpointSnapshot?.active == true)

        // 2. computer.live_input_queued sets transientNotice ("已融入：...") without touching execution/checkpoint.
        let queued = try SkyRealtimeWire.encodeJSON([
            "type": "computer.live_input_queued",
            "text": "把耳朵画大一点并加上蝴蝶结装饰",
        ])
        sky.handleServerJSON(queued)
        #expect(sky.transientNotice == "已融入：把耳朵画大一点并加上蝴蝶结装饰")
        #expect(sky.isExecutingActions == true)
        #expect(sky.activeCheckpointSnapshot?.active == true)

        // Truncates smoothly at 16 characters for longer queued prompts.
        let queuedLong = try SkyRealtimeWire.encodeJSON([
            "type": "computer.live_input_queued",
            "text": "一二三四五六七八九十十一十二十三十四十五",
        ])
        sky.handleServerJSON(queuedLong)
        #expect(sky.transientNotice == "已融入：一二三四五六七八九十十一十二十三")
        #expect(sky.isExecutingActions == true)
        #expect(sky.activeCheckpointSnapshot?.active == true)

        // 3. Full-duplex typed prompt while busy appends user bubble without bumping turnGeneration or stopping actions.
        sky.draftPrompt = "眼睛画亮一点"
        sky.sendTypedPrompt()
        #expect(sky.draftPrompt.isEmpty)
        #expect(sky.isExecutingActions == true)
        #expect(sky.currentTurnGeneration == genBefore)
        #expect(sky.activeCheckpointSnapshot?.active == true)
        #expect(sky.transientNotice == "已融入下一步")
        #expect(sky.logs.last?.role == .user)
        #expect(sky.logs.last?.text == "眼睛画亮一点")

        // 4. Explicit typed stop word while busy immediately interrupts instead of queuing.
        sky.draftPrompt = "别画了"
        sky.sendTypedPrompt()
        #expect(sky.isExecutingActions == false)
        #expect(sky.isUserSpeaking == false)
        #expect(sky.isHearingSound == false)
        #expect(sky.livePartialCaption.isEmpty)
        #expect(sky.status == "已停止")
        #expect(sky.isBusy == false)
        #expect(sky.activeCheckpointSnapshot == nil)
        #expect(sky.currentTurnGeneration > genBefore)

        sky.stop()
    }

    @Test("Stop button when idle disconnects cleanly, isBusy covers all active phases, and 2xEsc stops idle session")
    @MainActor
    func stopWhenIdleAndBusyPhasesAndDoubleEsc() throws {
        let suiteName = "dev.umminfer.tests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let sky = SkyLiveController(userDefaults: defaults, persistenceEnabled: false)

        // 1. Verify isBusy covers every active phase.
        sky.isActive = true
        for busyStatus in ["Thinking…", "Executing (2 actions)…", "Speaking…", "Live · Observing result…", "思考中…"] {
            sky.status = busyStatus
            #expect(sky.isBusy == true)
        }
        sky.status = "Live · Watching screen"
        #expect(sky.isBusy == false)
        sky.status = "已停止"
        #expect(sky.isBusy == false)
        #expect(sky.shortStatusLabel == "已停止")

        // 2. triggerHumanInterrupt(reason: "stop_button") clears voice & task state cleanly.
        sky.isExecutingActions = true
        sky.isUserSpeaking = true
        sky.isHearingSound = true
        sky.livePartialCaption = "测试字幕"
        sky.triggerHumanInterrupt(reason: "stop_button")
        #expect(sky.isActive == true)
        #expect(sky.isExecutingActions == false)
        #expect(sky.isUserSpeaking == false)
        #expect(sky.isHearingSound == false)
        #expect(sky.livePartialCaption.isEmpty)
        #expect(sky.status == "已停止")
        #expect(sky.isBusy == false)

        // 3. stop() when idle cleanly flips isActive, isMicEnabled, isExecutingActions to false.
        sky.isMicEnabled = true
        sky.isExecutingActions = false
        sky.stop()
        #expect(sky.isActive == false)
        #expect(sky.isMicEnabled == false)
        #expect(sky.isExecutingActions == false)
        #expect(sky.status == "Idle")

        // 4. 2xEsc ("double_esc" and "double_escape") when idle stops Sky completely.
        for escReason in ["double_esc", "double_escape"] {
            sky.isActive = true
            sky.isMicEnabled = true
            sky.status = "Live · Watching screen"
            #expect(sky.isBusy == false)
            sky.triggerHumanInterrupt(reason: escReason)
            #expect(sky.isActive == false)
            #expect(sky.isMicEnabled == false)
            #expect(sky.isExecutingActions == false)
        }

        // 5. Explicit stop word detection covers Chinese & English keywords cleanly.
        for word in ["停", "停下", "停止", "别画了", "取消", "stop", "STOP!", "cancel", "pause", "halt"] {
            #expect(SkyLiveController.isExplicitStopCommand(word) == true)
        }
        #expect(SkyLiveController.isExplicitStopCommand("画大一点") == false)
        #expect(SkyLiveController.isExplicitStopCommand("不要停止继续画") == false)
    }

    @Test("Bottom-right danmaku overlay keeps latest 4 dialogue/action bubbles and suppresses thinking cards")
    @MainActor
    func overlayDanmakuFiltersThinkingCardsAndCapsBubbles() {
        let overlay = SkyOverlayController()
        let logs: [SkyLogEntry] = [
            SkyLogEntry(role: .system, text: "connected"),
            SkyLogEntry(role: .user, text: "打开 Chrome"),
            SkyLogEntry(role: .action, text: "open_app Google Chrome"),
            SkyLogEntry(role: .assistant, text: "", thinking: "很长的一段内部思考过程不应该弹在右下角弹幕里", isThinkingActive: true),
            SkyLogEntry(role: .assistant, text: "已打开 Chrome"),
            SkyLogEntry(role: .user, text: "画个笑脸"),
            SkyLogEntry(role: .action, text: "draw_fourier (48 段)"),
            SkyLogEntry(role: .assistant, text: "笑脸画好了"),
        ]
        overlay.updateBubbles(
            logs,
            status: "已连接",
            isExecuting: false,
            isThinking: true,
            thinkingPreview: "长思考文本不应出现",
            micLevel: 0.2,
            isHearingSound: true,
            isUserSpeaking: true,
            livePartialCaption: "帮我再画个太阳"
        )
        // Must keep at most 4 newest non-system non-empty bubbles (no thinking-only entry!).
        #expect(overlay.state.bubbles.count == 4)
        #expect(overlay.state.bubbles.map(\.text) == [
            "已打开 Chrome",
            "画个笑脸",
            "draw_fourier (48 段)",
            "笑脸画好了",
        ])
        #expect(overlay.state.isThinking == true)
        #expect(overlay.state.livePartialCaption == "帮我再画个太阳")
        #expect(overlay.state.isOverlayActive == true)
        overlay.hide()
        #expect(overlay.state.bubbles.isEmpty)
        #expect(overlay.state.isOverlayActive == false)
    }

    @Test func scrollCommandParsesOptionalTargetCoords() {
        let targeted = SkyParsedCommand.parse(from: [
            "kind": "scroll",
            "raw": "scroll -500,0 @800,350",
            "dy": -500,
            "dx": 0,
            "x": 800,
            "y": 350,
        ])
        #expect(targeted != nil)
        #expect(targeted?.kind == "scroll")
        #expect(targeted?.dy == -500)
        #expect(targeted?.dx == 0)
        #expect(targeted?.x == 800)
        #expect(targeted?.y == 350)

        let plain = SkyParsedCommand.parse(from: [
            "kind": "scroll",
            "raw": "scroll -400,0",
            "dy": -400,
            "dx": 0,
        ])
        #expect(plain != nil)
        #expect(plain?.x == nil)
        #expect(plain?.y == nil)

        let zoom = SkyParsedCommand.parse(from: [
            "kind": "zoom_region",
            "raw": "zoom_region 949,144,24",
            "x": 949,
            "y": 144,
            "radius": 24,
        ])
        #expect(zoom != nil)
        #expect(zoom?.kind == "zoom_region")
        #expect(zoom?.x == 949)
        #expect(zoom?.y == 144)
        #expect(zoom?.radius == 24)
    }

    @Test func adaptiveVisionGridMatchesEveryDisplayAndVLMBackend() {
        let dsv = SkyVisionGridSpec.infer(modelName: "deepseek-v41-native")
        #expect(dsv.cellPx == 42)
        #expect(dsv.maxImageTokens == 1024)
        #expect(dsv.rowNewline == true)

        let ink = SkyVisionGridSpec.infer(modelName: "inkling2-native")
        #expect(ink.cellPx == 40)
        #expect(ink.maxImageTokens == 1024)
        #expect(ink.rowNewline == false)

        let cpm = SkyVisionGridSpec.infer(modelName: "minicpm-o-4.5")
        #expect(cpm.cellPx == 28)
        #expect(cpm.rowNewline == false)

        // Server wire JSON round-trip
        let parsed = SkyVisionGridSpec.parse(from: [
            "patch_size": 20,
            "merge_size": 2,
            "cell_px": 40,
            "max_image_tokens": 1024,
            "row_newline": false,
            "coord_mode": "image_pixels",
        ])
        #expect(parsed == ink)

        // 16:9 2K (2560x1440) -> exact zero-pad cell-aligned sizes per backend
        let dsv2k = dsv.planAdaptiveCaptureSize(logicalWidth: 2560, logicalHeight: 1440)
        #expect(dsv2k.width == 1722 && dsv2k.height == 966)
        #expect(dsv.tokenCount(width: dsv2k.width, height: dsv2k.height) <= 1024)

        let ink2k = ink.planAdaptiveCaptureSize(logicalWidth: 2560, logicalHeight: 1440)
        #expect(ink2k.width == 1640 && ink2k.height == 920)
        #expect(ink.tokenCount(width: ink2k.width, height: ink2k.height) <= 1024)

        // MacBook 14" (1512x982) & 13" (1440x900) fit inside 1024 tokens -> exact 1:1!
        for spec in [dsv, ink] {
            let mbp14 = spec.planAdaptiveCaptureSize(logicalWidth: 1512, logicalHeight: 982)
            #expect(mbp14.width == 1512 && mbp14.height == 982)
            let air13 = spec.planAdaptiveCaptureSize(logicalWidth: 1440, logicalHeight: 900)
            #expect(air13.width == 1440 && air13.height == 900)
        }

        // 21:9 Ultrawide (3440x1440) & 9:16 Portrait (1440x2560)
        let dsvUW = dsv.planAdaptiveCaptureSize(logicalWidth: 3440, logicalHeight: 1440)
        #expect(dsvUW.width == 2016 && dsvUW.height == 840)
        #expect(dsv.tokenCount(width: dsvUW.width, height: dsvUW.height) <= 1024)

        let inkUW = ink.planAdaptiveCaptureSize(logicalWidth: 3440, logicalHeight: 1440)
        #expect(inkUW.width == 1920 && inkUW.height == 800)
        #expect(ink.tokenCount(width: inkUW.width, height: inkUW.height) <= 1024)

        let dsvPort = dsv.planAdaptiveCaptureSize(logicalWidth: 1440, logicalHeight: 2560)
        #expect(dsvPort.width == 966 && dsvPort.height == 1722)
        #expect(dsv.tokenCount(width: dsvPort.width, height: dsvPort.height) <= 1024)
    }

    @Test func displayGeometryRoundTripSingleAndMultiMonitorOffsetOrigin() {
        // Primary 2560x1440 mapped to 1722x966 model space
        let g2k = SkyDisplayGeometry(
            displayID: 1,
            bounds: CGRect(x: 0, y: 0, width: 2560, height: 1440),
            captureWidth: 1722,
            captureHeight: 966
        )
        for sample in [CGPoint(x: 932, y: 173), CGPoint(x: 2317, y: 1319), CGPoint(x: 1260, y: 576)] {
            let m = g2k.globalToModel(sample)
            let back = g2k.modelToGlobal(x: m.x, y: m.y)
            #expect(abs(back.x - sample.x) < 0.01)
            #expect(abs(back.y - sample.y) < 0.01)
        }

        // Secondary display positioned to the LEFT with negative origin (-1920, 120)
        let gLeft = SkyDisplayGeometry(
            displayID: 2,
            bounds: CGRect(x: -1920, y: 120, width: 1920, height: 1080),
            captureWidth: 1722,
            captureHeight: 966
        )
        let globalPt = CGPoint(x: -960, y: 660)  // exact center of left display
        let modelPt = gLeft.globalToModel(globalPt)
        #expect(abs(modelPt.x - 861.0) < 0.01)
        #expect(abs(modelPt.y - 483.0) < 0.01)
        let mappedBack = gLeft.modelToGlobal(x: modelPt.x, y: modelPt.y)
        #expect(abs(mappedBack.x - globalPt.x) < 0.01)
        #expect(abs(mappedBack.y - globalPt.y) < 0.01)
        let ovLocal = gLeft.globalToOverlayLocal(globalPt)
        #expect(abs(ovLocal.x - 960.0) < 0.01)
        #expect(abs(ovLocal.y - 540.0) < 0.01)

        // Multi-monitor CG -> AppKit Y flip uses primary screen height (1440)
        let ak = SkyDisplayGeometry.globalCGToAppKit(CGPoint(x: -960, y: 660), primaryScreenHeight: 1440)
        #expect(ak.x == -960 && ak.y == 780)
    }

    @Test func encodeScreenFrameEmitsModelSpaceDimensionsAndLogicalMeta() throws {
        let g = SkyDisplayGeometry(
            displayID: 3,
            bounds: CGRect(x: 0, y: 0, width: 2560, height: 1440),
            captureWidth: 1722,
            captureHeight: 966
        )
        let frame = SkyScreenFrame(
            jpegData: Data([0xFF, 0xD8, 0xFF, 0xD9]),
            logicalWidth: 2560,
            logicalHeight: 1440,
            geometry: g,
            cursorX: 861,
            cursorY: 483,
            frontApp: "Chrome",
            windowTitle: "Gomoku",
            focusedRole: "AXWebArea",
            axElements: "[1] Btn \"开始\" (627,120)",
            secureInput: false,
            frameSeq: 1
        )
        let wire = try SkyRealtimeWire.encodeScreenFrame(frame)
        let data = try #require(wire.data(using: .utf8))
        let root = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect((root["width"] as? Int) == 1722)
        #expect((root["height"] as? Int) == 966)
        #expect((root["logical_width"] as? Int) == 2560)
        #expect((root["logical_height"] as? Int) == 1440)
    }

    @Test("Session update enables fused single-pass + async_tools + workspace profile by default")
    func encodeSessionUpdateFusedAsyncDefaults() throws {
        let raw = try SkyRealtimeWire.encodeSessionUpdate(
            screenWidth: 1280,
            screenHeight: 720
        )
        let obj = try #require(
            JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any]
        )
        let sess = try #require(obj["session"] as? [String: Any])
        let cu = try #require(sess["computer_use"] as? [String: Any])
        #expect(cu["fuse_frame_query"] as? Bool == true)
        #expect(cu["async_tools"] as? Bool == true)
        #expect(cu["skill_profile"] as? String == "workspace")
        #expect(cu["interleaved_dual_engine"] == nil)

        let rawOpt = try SkyRealtimeWire.encodeSessionUpdate(
            screenWidth: 1280,
            screenHeight: 720,
            skillProfile: "rts",
            interleavedDualEngine: true
        )
        let objOpt = try #require(
            JSONSerialization.jsonObject(with: Data(rawOpt.utf8)) as? [String: Any]
        )
        let cuOpt = try #require((objOpt["session"] as? [String: Any])?["computer_use"] as? [String: Any])
        #expect(cuOpt["skill_profile"] as? String == "rts")
        #expect(cuOpt["interleaved_dual_engine"] as? Bool == true)
    }

    @Test("Async tool result & cancel wire encoders match realtime_api.cpp schema")
    func encodeAsyncToolResultAndCancel() throws {
        let resRaw = try SkyRealtimeWire.encodeAsyncToolResult(
            batchID: "sky-42",
            kind: "web_search",
            ok: true,
            summary: "web_search finished",
            output: "Found 3 vendor quotes",
            triggerTurn: true
        )
        let res = try #require(JSONSerialization.jsonObject(with: Data(resRaw.utf8)) as? [String: Any])
        #expect(res["type"] as? String == "computer.async.result")
        #expect(res["batch_id"] as? String == "sky-42")
        #expect(res["kind"] as? String == "web_search")
        #expect(res["ok"] as? Bool == true)
        #expect(res["output"] as? String == "Found 3 vendor quotes")
        #expect(res["trigger_turn"] as? Bool == true)

        let cancelRaw = try SkyRealtimeWire.encodeAsyncToolCancel(
            batchID: "sky-42",
            reason: "user_cancelled",
            triggerTurn: false
        )
        let cancel = try #require(JSONSerialization.jsonObject(with: Data(cancelRaw.utf8)) as? [String: Any])
        #expect(cancel["type"] as? String == "computer.async.cancel")
        #expect(cancel["batch_id"] as? String == "sky-42")
        #expect(cancel["reason"] as? String == "user_cancelled")
        #expect(cancel["trigger_turn"] as? Bool == false)
    }

    @Test("Guardian voice and typed decision parser distinguishes approve, deny, and unrelated speech")
    @MainActor
    func guardianDecisionParser() {
        #expect(SkyLiveController.parseGuardianDecision("允许") == true)
        #expect(SkyLiveController.parseGuardianDecision("好的，允许执行。") == true)
        #expect(SkyLiveController.parseGuardianDecision("Allow") == true)
        #expect(SkyLiveController.parseGuardianDecision("拒绝") == false)
        #expect(SkyLiveController.parseGuardianDecision("不允许，取消吧") == false)
        #expect(SkyLiveController.parseGuardianDecision("deny") == false)
        #expect(SkyLiveController.parseGuardianDecision("打开浏览器查天气") == nil)
    }

    @Test("Casual Chinese/English stop commands and post-action settle profiles match visual sync contract")
    func stopCommandsAndSettleClassifier() {
        #expect(SkyLiveController.isExplicitStopCommand("行了 ok 了") == true)
        #expect(SkyLiveController.isExplicitStopCommand("好了。") == true)
        #expect(SkyLiveController.isExplicitStopCommand("不用了") == true)
        #expect(SkyLiveController.isExplicitStopCommand("不玩了") == true)
        #expect(SkyLiveController.isExplicitStopCommand("停手") == true)
        #expect(SkyLiveController.isExplicitStopCommand("打开 Chrome 玩游戏") == false)

        let openApp = SkyParsedCommand.parse(from: ["kind": "open_app", "app": "Lark"])!
        let cmdShift5 = SkyParsedCommand.parse(from: ["kind": "hotkey", "keys": "cmd+shift+5"])!
        let cmdW = SkyParsedCommand.parse(from: ["kind": "hotkey", "keys": "cmd+w"])!
        let typeURL = SkyParsedCommand.parse(from: ["kind": "type", "text": "https://example.com"])!
        let pressRet = SkyParsedCommand.parse(from: ["kind": "press", "key": "return"])!
        let clickCmd = SkyParsedCommand.parse(from: ["kind": "click", "x": 500, "y": 400])!
        let arrowRight = SkyParsedCommand.parse(from: ["kind": "press", "key": "right"])!
        let dragCmd = SkyParsedCommand.parse(from: ["kind": "drag", "x": 100, "y": 100, "x2": 200, "y2": 200])!

        #expect(SkyLiveController.classifyPostActionSettle([openApp]) == .launch)
        #expect(SkyLiveController.classifyPostActionSettle([cmdShift5]) == .transition)
        #expect(SkyLiveController.classifyPostActionSettle([cmdW]) == .transition)
        #expect(SkyLiveController.classifyPostActionSettle([typeURL, pressRet]) == .transition)
        #expect(SkyLiveController.classifyPostActionSettle([clickCmd]) == .interactive)
        #expect(SkyLiveController.classifyPostActionSettle([arrowRight]) == .fast)
        #expect(SkyLiveController.classifyPostActionSettle([dragCmd]) == .fast)
    }

    @Test("Diagnostic log report captures lastError, endpoint, and system/action logs for clipboard copy")
    @MainActor
    func diagnosticLogReportIncludesErrorAndLogs() {
        let controller = SkyLiveController(
            userDefaults: UserDefaults(suiteName: "SkyDiagnosticCopyTest.\(UUID().uuidString)")!
        )
        controller.lastError = "WebSocket closed: code=1006 unexpected EOF"
        controller.logs = [
            SkyLogEntry(role: .system, text: "connecting ws://127.0.0.1:43501/v1/realtime"),
            SkyLogEntry(role: .action, text: "click 420,310"),
        ]
        let report = controller.diagnosticLogReport()
        #expect(report.contains("=== ummmlx Sky Diagnostic Log ==="))
        #expect(report.contains("endpoint: "))
        #expect(report.contains("lastError: WebSocket closed: code=1006 unexpected EOF"))
        #expect(report.contains("[system] connecting ws://127.0.0.1:43501/v1/realtime"))
        #expect(report.contains("[action] click 420,310"))
    }
}
