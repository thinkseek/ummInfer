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
}
