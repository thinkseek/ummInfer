// SPDX-License-Identifier: Apache-2.0
// Native macOS CGEvent desktop action synthesizer for ummInfer Sky.
// Stamped with kSkySyntheticEventTag so SkyHumanPriorityGuard distinguishes AI
// events from physical user mouse/keyboard input with 100% fidelity.

import AppKit
import Carbon.HIToolbox
import CoreGraphics
import Foundation

/// Magic stamp written to `CGEventField.eventSourceUserData` on every synthetic
/// event emitted by Sky so the human-priority guard ignores AI-generated motion.
let kSkySyntheticEventTag: Int64 = 0x534B_5931  // "SKY1"

struct SkyParsedCommand: Equatable, Sendable {
    let kind: String
    let raw: String
    let x: Double?
    let y: Double?
    let x2: Double?
    let y2: Double?
    let dx: Double?
    let dy: Double?
    let radius: Double?
    let width: Double?
    let height: Double?
    let ms: Int?
    let speed: String
    let text: String?
    let keys: String?
    let key: String?
    let shape: String?
    let label: String?
    let summary: String?
    let query: String?
    let url: String?
    let app: String?
    let command: String?

    static func parse(from dict: [String: Any]) -> SkyParsedCommand? {
        guard let kind = dict["kind"] as? String else { return nil }
        return SkyParsedCommand(
            kind: kind,
            raw: (dict["raw"] as? String) ?? kind,
            x: (dict["x"] as? NSNumber)?.doubleValue,
            y: (dict["y"] as? NSNumber)?.doubleValue,
            x2: (dict["x2"] as? NSNumber)?.doubleValue,
            y2: (dict["y2"] as? NSNumber)?.doubleValue,
            dx: (dict["dx"] as? NSNumber)?.doubleValue,
            dy: (dict["dy"] as? NSNumber)?.doubleValue,
            radius: (dict["radius"] as? NSNumber)?.doubleValue,
            width: (dict["width"] as? NSNumber)?.doubleValue,
            height: (dict["height"] as? NSNumber)?.doubleValue,
            ms: (dict["ms"] as? NSNumber)?.intValue,
            speed: (dict["speed"] as? String) ?? "balanced",
            text: dict["text"] as? String,
            keys: dict["keys"] as? String,
            key: dict["key"] as? String,
            shape: dict["shape"] as? String,
            label: dict["label"] as? String,
            summary: dict["summary"] as? String,
            query: dict["query"] as? String,
            url: dict["url"] as? String,
            app: dict["app"] as? String,
            command: dict["command"] as? String
        )
    }
}

struct SkyCommandExecOutcome: Sendable {
    let index: Int
    let kind: String
    let ok: Bool
    let output: String?
    let error: String?
}

@MainActor
final class SkyDesktopExecutor {
    private var isAborted: Bool = false
    private var lastTargetPID: pid_t?

    static func hasAccessibilityPermission(prompt: Bool = false) -> Bool {
        if prompt {
            let opts = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
            return AXIsProcessTrustedWithOptions(opts)
        }
        return AXIsProcessTrusted()
    }

    func abortCurrentBatch() {
        isAborted = true
    }

    /// Resolves common English/Chinese macOS app names & aliases (e.g. "Chrome"
    /// -> "Google Chrome", "浏览器" -> installed browser, "文本编辑" -> "TextEdit").
    nonisolated static func resolveAppName(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return trimmed }
        let key = trimmed.lowercased()
        let directAliases: [String: [String]] = [
            "chrome": ["Google Chrome"],
            "google chrome": ["Google Chrome"],
            "谷歌浏览器": ["Google Chrome"],
            "谷歌": ["Google Chrome"],
            "浏览器": ["Google Chrome", "Safari"],
            "browser": ["Google Chrome", "Safari"],
            "safari": ["Safari"],
            "safari浏览器": ["Safari"],
            "文本编辑": ["TextEdit"],
            "记事本": ["TextEdit"],
            "textedit": ["TextEdit"],
            "备忘录": ["Notes"],
            "notes": ["Notes"],
            "终端": ["Terminal"],
            "terminal": ["Terminal"],
            "访达": ["Finder"],
            "finder": ["Finder"],
            "计算器": ["Calculator"],
            "calculator": ["Calculator"],
            "系统设置": ["System Settings", "System Preferences"],
            "设置": ["System Settings", "System Preferences"],
            "settings": ["System Settings", "System Preferences"],
            "system settings": ["System Settings", "System Preferences"],
            "日历": ["Calendar"],
            "calendar": ["Calendar"],
            "邮件": ["Mail"],
            "mail": ["Mail"],
            "音乐": ["Music"],
            "music": ["Music"],
            "微信": ["WeChat"],
            "wechat": ["WeChat"],
            "飞书": ["Lark", "Feishu"],
            "lark": ["Lark", "Feishu"],
            "feishu": ["Feishu", "Lark"],
            "vscode": ["Visual Studio Code"],
            "vs code": ["Visual Studio Code"],
        ]
        let searchDirs = ["/Applications", "/System/Applications", "/System/Applications/Utilities"]
        func isInstalled(_ name: String) -> Bool {
            let fm = FileManager.default
            for dir in searchDirs {
                if fm.fileExists(atPath: "\(dir)/\(name).app") { return true }
            }
            return false
        }
        if let candidates = directAliases[key] {
            for c in candidates where isInstalled(c) {
                return c
            }
            return candidates[0]
        }
        if isInstalled(trimmed) {
            return trimmed
        }
        let fm = FileManager.default
        for dir in searchDirs {
            guard let items = try? fm.contentsOfDirectory(atPath: dir) else { continue }
            for item in items where item.hasSuffix(".app") {
                let base = String(item.dropLast(4))
                if base.lowercased() == key || base.lowercased().contains(key) {
                    return base
                }
            }
        }
        return trimmed
    }

    /// Moves `ummmlx`'s own windows behind other apps when a click/drag point
    /// targets coordinates behind our window (since ScreenCaptureKit excludes
    /// `ummmlx`'s window from screenshots).
    private func stepAsideIfOwnWindowCovers(_ cgPoint: CGPoint) async {
        guard let mainScreen = NSScreen.screens.first else { return }
        let screenHeight = mainScreen.frame.height
        let appKitPoint = NSPoint(x: cgPoint.x, y: screenHeight - cgPoint.y)
        var movedAside = false
        for win in NSApp.windows where win.isVisible && !win.ignoresMouseEvents {
            if win.frame.contains(appKitPoint) {
                win.orderBack(nil)
                movedAside = true
            }
        }
        if movedAside {
            NSApp.deactivate()
            try? await Task.sleep(nanoseconds: 90_000_000)
        }
    }

    /// Ensures `ummmlx` itself does not hold keyboard focus when posting `type`,
    /// `hotkey`, or `press` so AI input lands in the target app rather than our UI.
    private func ensureExternalAppFocused() async -> String {
        let myPID = ProcessInfo.processInfo.processIdentifier
        if let front = NSWorkspace.shared.frontmostApplication,
           front.processIdentifier != myPID {
            lastTargetPID = front.processIdentifier
            return front.localizedName ?? "Desktop"
        }
        var targetPID = lastTargetPID
        if let pid = targetPID,
           NSRunningApplication(processIdentifier: pid)?.isTerminated != false {
            targetPID = nil
        }
        if targetPID == nil {
            targetPID = SkyScreenCapture.resolveTopmostExternalApp()?.pid
        }
        if let pid = targetPID,
           let app = NSRunningApplication(processIdentifier: pid) {
            app.activate(options: [.activateAllWindows])
            lastTargetPID = pid
            for _ in 0..<8 {
                try? await Task.sleep(nanoseconds: 35_000_000)
                if NSWorkspace.shared.frontmostApplication?.processIdentifier == pid {
                    break
                }
            }
            return app.localizedName ?? "App"
        }
        return NSWorkspace.shared.frontmostApplication?.localizedName ?? "Desktop"
    }

    /// Resolves & clamps coordinates to the active display's logical point
    /// space `[0..W-1, 0..H-1]`, automatically scaling normalized `(0..1, 0..1)`
    /// coordinates if a model ever emits them.
    nonisolated static func resolveLogicalPoint(
        x: Double,
        y: Double,
        screenWidth: Double,
        screenHeight: Double
    ) -> CGPoint {
        let w = max(1.0, screenWidth)
        let h = max(1.0, screenHeight)
        var rx = x
        var ry = y
        if rx > 0.0 && rx <= 1.0 && ry > 0.0 && ry <= 1.0 {
            rx *= w
            ry *= h
        }
        rx = min(max(0.0, rx), w - 1.0)
        ry = min(max(0.0, ry), h - 1.0)
        return CGPoint(x: rx, y: ry)
    }

    private func mainScreenLogicalSize() -> (Double, Double) {
        let f = NSScreen.screens.first?.frame ?? CGRect(x: 0, y: 0, width: 1440, height: 900)
        return (Double(f.width), Double(f.height))
    }

    private func currentFrontAppName() -> String {
        let myPID = ProcessInfo.processInfo.processIdentifier
        if let front = NSWorkspace.shared.frontmostApplication,
           front.processIdentifier != myPID {
            lastTargetPID = front.processIdentifier
            return front.localizedName ?? "Desktop"
        }
        return SkyScreenCapture.resolveTopmostExternalApp()?.name ?? "Desktop"
    }

    func executeBatch(
        _ commands: [SkyParsedCommand],
        overlay: SkyOverlayController?
    ) async -> (results: [SkyCommandExecOutcome], aborted: Bool, hasDone: Bool) {
        isAborted = false
        var outcomes: [SkyCommandExecOutcome] = []
        var hasDone = false

        var idx = 0
        while idx < commands.count {
            if isAborted || Task.isCancelled {
                return (outcomes, true, hasDone)
            }
            let cmd = commands[idx]
            if cmd.kind == "done" {
                hasDone = true
                outcomes.append(SkyCommandExecOutcome(index: idx, kind: cmd.kind, ok: true, output: cmd.summary, error: nil))
                break
            }
            // Coalesce connected consecutive `drag` segments (e.g. from native
            // `draw_strokes`) into one continuous mouse-down polyline stroke so
            // canvas freehand drawings stay buttery-smooth and 3x faster!
            if cmd.kind == "drag",
               let sx = cmd.x, let sy = cmd.y, let ex = cmd.x2, let ey = cmd.y2 {
                let (sw, sh) = mainScreenLogicalSize()
                var chainPts: [CGPoint] = [
                    Self.resolveLogicalPoint(x: sx, y: sy, screenWidth: sw, screenHeight: sh),
                    Self.resolveLogicalPoint(x: ex, y: ey, screenWidth: sw, screenHeight: sh),
                ]
                var endIdx = idx
                while endIdx + 1 < commands.count && commands[endIdx + 1].kind == "drag" {
                    let nxt = commands[endIdx + 1]
                    guard let nx1 = nxt.x, let ny1 = nxt.y, let nx2 = nxt.x2, let ny2 = nxt.y2 else { break }
                    let pStart = Self.resolveLogicalPoint(x: nx1, y: ny1, screenWidth: sw, screenHeight: sh)
                    let pEnd = Self.resolveLogicalPoint(x: nx2, y: ny2, screenWidth: sw, screenHeight: sh)
                    let prevEnd = chainPts.last!
                    if hypot(prevEnd.x - pStart.x, prevEnd.y - pStart.y) > 4.0 {
                        break
                    }
                    chainPts.append(pEnd)
                    endIdx += 1
                }
                if endIdx > idx {
                    await executePolylineDrag(points: chainPts, speed: cmd.speed, overlay: overlay)
                    for j in idx...endIdx {
                        outcomes.append(SkyCommandExecOutcome(
                            index: j,
                            kind: "drag",
                            ok: !isAborted,
                            output: j == endIdx ? "Drew continuous stroke (\(chainPts.count) pts)" : nil,
                            error: nil
                        ))
                    }
                    idx = endIdx + 1
                    continue
                }
            }
            do {
                let output = try await executeOne(cmd, overlay: overlay)
                outcomes.append(SkyCommandExecOutcome(index: idx, kind: cmd.kind, ok: true, output: output, error: nil))
            } catch {
                outcomes.append(SkyCommandExecOutcome(index: idx, kind: cmd.kind, ok: false, output: nil, error: error.localizedDescription))
            }
            idx += 1
        }
        return (outcomes, isAborted, hasDone)
    }

    private func executePolylineDrag(
        points: [CGPoint],
        speed: String,
        overlay: SkyOverlayController?
    ) async {
        guard points.count >= 2 else { return }
        let start = points[0]
        await stepAsideIfOwnWindowCovers(start)
        await smoothMove(to: start, speed: speed, overlay: overlay)
        guard !isAborted else { return }
        postMouse(.leftMouseDown, at: start, button: .left, clickState: 1)
        try? await Task.sleep(nanoseconds: 24_000_000)
        for seg in 0..<(points.count - 1) {
            if isAborted { break }
            let p0 = points[seg]
            let p1 = points[seg + 1]
            let subSteps = max(3, min(8, Int(hypot(p1.x - p0.x, p1.y - p0.y) / 14.0)))
            for i in 1...subSteps {
                if isAborted { break }
                let t = Double(i) / Double(subSteps)
                let pt = CGPoint(x: p0.x + (p1.x - p0.x) * t, y: p0.y + (p1.y - p0.y) * t)
                postMouse(.leftMouseDragged, at: pt, button: .left, clickState: 1)
                overlay?.moveCursor(to: pt)
                try? await Task.sleep(nanoseconds: 7_000_000)
            }
        }
        postMouse(.leftMouseUp, at: points.last!, button: .left, clickState: 1)
        try? await Task.sleep(nanoseconds: 20_000_000)
    }

    private func executeOne(_ cmd: SkyParsedCommand, overlay: SkyOverlayController?) async throws -> String? {
        switch cmd.kind {
        case "web_search":
            let q = (cmd.query ?? cmd.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !q.isEmpty else { return nil }
            return try await runWebSearch(query: q)

        case "fetch_url":
            let rawURL = (cmd.url ?? cmd.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !rawURL.isEmpty else { return nil }
            return try await runFetchURL(rawURL)

        case "open_url":
            let rawURL = (cmd.url ?? cmd.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard let url = URL(string: rawURL),
                  let scheme = url.scheme?.lowercased(),
                  scheme == "http" || scheme == "https" else {
                throw NSError(domain: "SkyTool", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid HTTP(S) URL: \(rawURL)"])
            }
            let opened = NSWorkspace.shared.open(url)
            if opened {
                try? await Task.sleep(nanoseconds: 250_000_000)
                let frontName = currentFrontAppName()
                return "Opened \(rawURL) in \(frontName)."
            }
            return "Failed to open \(rawURL)."

        case "open_app":
            let rawApp = (cmd.app ?? cmd.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !rawApp.isEmpty else { return nil }
            let app = Self.resolveAppName(rawApp)
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
            proc.arguments = ["-a", app]
            try proc.run()
            proc.waitUntilExit()
            if proc.terminationStatus != 0 {
                throw NSError(domain: "SkyTool", code: Int(proc.terminationStatus),
                              userInfo: [NSLocalizedDescriptionKey: "Could not open app '\(rawApp)' (resolved '\(app)')"])
            }
            let myPID = ProcessInfo.processInfo.processIdentifier
            for _ in 0..<14 {
                try? await Task.sleep(nanoseconds: 50_000_000)
                if let front = NSWorkspace.shared.frontmostApplication,
                   front.processIdentifier != myPID,
                   (front.localizedName?.localizedCaseInsensitiveContains(app) == true ||
                    app.localizedCaseInsensitiveContains(front.localizedName ?? "") == true) {
                    lastTargetPID = front.processIdentifier
                    break
                }
            }
            let frontName = currentFrontAppName()
            return "Opened app '\(app)' (frontmost: \(frontName))"

        case "shell":
            let command = (cmd.command ?? cmd.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !command.isEmpty else { return nil }
            return try await runShellCommand(command)

        case "move":
            guard let x = cmd.x, let y = cmd.y else { return nil }
            let (sw, sh) = mainScreenLogicalSize()
            let pt = Self.resolveLogicalPoint(x: x, y: y, screenWidth: sw, screenHeight: sh)
            await smoothMove(to: pt, speed: cmd.speed, overlay: overlay)
            return "Moved cursor to (\(Int(pt.x)),\(Int(pt.y)))"

        case "click", "double_click", "right_click":
            let target: CGPoint
            if let x = cmd.x, let y = cmd.y {
                let (sw, sh) = mainScreenLogicalSize()
                target = Self.resolveLogicalPoint(x: x, y: y, screenWidth: sw, screenHeight: sh)
                await stepAsideIfOwnWindowCovers(target)
                await smoothMove(to: target, speed: cmd.speed, overlay: overlay)
            } else {
                target = CGEvent(source: nil)?.location ?? .zero
                await stepAsideIfOwnWindowCovers(target)
            }
            guard !isAborted else { return nil }
            overlay?.pulseCursor(at: target)
            if cmd.kind == "right_click" {
                postMouse(.rightMouseDown, at: target, button: .right, clickState: 1)
                try? await Task.sleep(nanoseconds: 30_000_000)
                postMouse(.rightMouseUp, at: target, button: .right, clickState: 1)
            } else if cmd.kind == "double_click" {
                for state in 1...2 {
                    postMouse(.leftMouseDown, at: target, button: .left, clickState: Int64(state))
                    try? await Task.sleep(nanoseconds: 22_000_000)
                    postMouse(.leftMouseUp, at: target, button: .left, clickState: Int64(state))
                    if state == 1 { try? await Task.sleep(nanoseconds: 40_000_000) }
                }
            } else {
                postMouse(.leftMouseDown, at: target, button: .left, clickState: 1)
                try? await Task.sleep(nanoseconds: 30_000_000)
                postMouse(.leftMouseUp, at: target, button: .left, clickState: 1)
            }
            // Wait briefly so the clicked window/text field finishes taking focus
            // before a chained `type` or `hotkey` runs in the same batch!
            try? await Task.sleep(nanoseconds: 75_000_000)
            let frontName = currentFrontAppName()
            return "\(cmd.kind) at (\(Int(target.x)),\(Int(target.y))) on \(frontName)"

        case "drag":
            guard let x1 = cmd.x, let y1 = cmd.y, let x2 = cmd.x2, let y2 = cmd.y2 else { return nil }
            let (sw, sh) = mainScreenLogicalSize()
            let start = Self.resolveLogicalPoint(x: x1, y: y1, screenWidth: sw, screenHeight: sh)
            let end = Self.resolveLogicalPoint(x: x2, y: y2, screenWidth: sw, screenHeight: sh)
            await stepAsideIfOwnWindowCovers(start)
            await smoothMove(to: start, speed: cmd.speed, overlay: overlay)
            guard !isAborted else { return nil }
            postMouse(.leftMouseDown, at: start, button: .left, clickState: 1)
            try? await Task.sleep(nanoseconds: 28_000_000)
            let steps = 12
            for i in 1...steps {
                if isAborted { break }
                let t = Double(i) / Double(steps)
                let pt = CGPoint(
                    x: start.x + (end.x - start.x) * t,
                    y: start.y + (end.y - start.y) * t
                )
                postMouse(.leftMouseDragged, at: pt, button: .left, clickState: 1)
                overlay?.moveCursor(to: pt)
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
            postMouse(.leftMouseUp, at: end, button: .left, clickState: 1)
            return "Dragged (\(Int(start.x)),\(Int(start.y)))->(\(Int(end.x)),\(Int(end.y)))"

        case "scroll":
            let dy = Int32((cmd.dy ?? 0).rounded())
            let dx = Int32((cmd.dx ?? 0).rounded())
            let cur = CGEvent(source: nil)?.location ?? .zero
            await stepAsideIfOwnWindowCovers(cur)
            if let ev = CGEvent(
                scrollWheelEvent2Source: nil,
                units: .pixel,
                wheelCount: 2,
                wheel1: dy,
                wheel2: dx,
                wheel3: 0
            ) {
                ev.setIntegerValueField(.eventSourceUserData, value: kSkySyntheticEventTag)
                ev.post(tap: .cghidEventTap)
            }
            return "Scrolled dy=\(dy),dx=\(dx)"

        case "type":
            guard let text = cmd.text, !text.isEmpty else { return nil }
            let frontName = await ensureExternalAppFocused()
            try await typeTextReliably(text)
            let preview = String(text.prefix(48))
            return "Typed \"\(preview)\" into \(frontName)"

        case "hotkey":
            guard let keys = cmd.keys, !keys.isEmpty else { return nil }
            let norm = keys.lowercased().replacingOccurrences(of: " ", with: "")
            let frontName: String
            if norm == "cmd+space" || norm == "command+space" {
                frontName = "Spotlight"
            } else {
                frontName = await ensureExternalAppFocused()
            }
            await postHotkey(keys)
            return "Pressed hotkey \(keys) in \(frontName)"

        case "press":
            guard let key = cmd.key, !key.isEmpty else { return nil }
            let frontName = await ensureExternalAppFocused()
            await postKeyPress(key, flags: [])
            return "Pressed \(key) in \(frontName)"

        case "wait":
            let ms = min(max(cmd.ms ?? 300, 10), 10_000)
            try? await Task.sleep(nanoseconds: UInt64(ms) * 1_000_000)
            return "Waited \(ms)ms"

        case "annotate":
            guard let overlay else { return nil }
            let shape = cmd.shape ?? "clear"
            if shape == "clear" {
                overlay.clearAnnotations()
            } else if shape == "circle", let x = cmd.x, let y = cmd.y {
                overlay.addAnnotation(.circle(
                    center: CGPoint(x: x, y: y),
                    radius: CGFloat(cmd.radius ?? 28),
                    label: cmd.label
                ))
            } else if shape == "rect", let x = cmd.x, let y = cmd.y,
                      let w = cmd.width, let h = cmd.height {
                overlay.addAnnotation(.rect(
                    rect: CGRect(x: x, y: y, width: w, height: h),
                    label: cmd.label
                ))
            } else if shape == "label", let x = cmd.x, let y = cmd.y, let lbl = cmd.label {
                overlay.addAnnotation(.label(point: CGPoint(x: x, y: y), text: lbl))
            }

        default:
            break
        }
        return nil
    }

    private func runWebSearch(query: String) async throws -> String {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) else {
            return "Invalid search query."
        }
        let feeds = [
            "https://www.bing.com/news/search?q=\(encoded)&format=rss",
            "https://news.google.com/rss/search?q=\(encoded)&hl=zh-CN&gl=CN&ceid=CN:zh-Hans",
        ]
        var results: [(title: String, snippet: String)] = []
        var seen = Set<String>()
        for feedURL in feeds where results.count < 5 {
            guard let url = URL(string: feedURL) else { continue }
            var req = URLRequest(url: url, timeoutInterval: 6.0)
            req.setValue("ummInfer-Sky/1.0", forHTTPHeaderField: "User-Agent")
            if let (data, _) = try? await URLSession.shared.data(for: req),
               let xml = String(data: data, encoding: .utf8) {
                for item in Self.extractRSSItems(fromXML: xml, limit: 5) {
                    let key = String(item.title.prefix(24))
                    if seen.insert(key).inserted {
                        results.append(item)
                        if results.count >= 5 { break }
                    }
                }
            }
        }
        if !results.isEmpty {
            return results.enumerated().map { idx, item in
                "\(idx + 1). \(item.title)\(item.snippet.isEmpty ? "" : " — \(item.snippet)")"
            }.joined(separator: "\n")
        }
        return "No results found for: \(query)"
    }

    private func runFetchURL(_ rawURL: String) async throws -> String {
        guard let url = URL(string: rawURL),
              let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https" else {
            throw NSError(domain: "SkyTool", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid HTTP(S) URL"])
        }
        var req = URLRequest(url: url, timeoutInterval: 8.0)
        req.setValue("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", forHTTPHeaderField: "User-Agent")
        let (data, _) = try await URLSession.shared.data(for: req)
        let raw = String(data: data, encoding: .utf8) ?? ""
        let cleaned = Self.stripHTML(raw)
        return String(cleaned.prefix(1400))
    }

    private func runShellCommand(_ command: String) async throws -> String {
        try await Task.detached(priority: .userInitiated) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/bin/zsh")
            proc.arguments = ["-lc", command]
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            try proc.run()
            let deadline = Date().addingTimeInterval(10.0)
            while proc.isRunning && Date() < deadline {
                try? await Task.sleep(nanoseconds: 50_000_000)
            }
            if proc.isRunning {
                proc.terminate()
            }
            let outData = pipe.fileHandleForReading.readDataToEndOfFile()
            let outStr = String(data: outData, encoding: .utf8) ?? ""
            let trimmed = outStr.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                return "(exit \(proc.terminationStatus))"
            }
            return String(trimmed.prefix(1400))
        }.value
    }

    nonisolated static func extractRSSItems(
        fromXML xml: String,
        limit: Int = 5
    ) -> [(title: String, snippet: String)] {
        guard let itemRx = try? NSRegularExpression(pattern: "<item>(.*?)</item>", options: [.dotMatchesLineSeparators]),
              let titleRx = try? NSRegularExpression(pattern: "<title>(.*?)</title>", options: [.dotMatchesLineSeparators]),
              let descRx = try? NSRegularExpression(pattern: "<description>(.*?)</description>", options: [.dotMatchesLineSeparators]) else {
            return []
        }
        let ns = xml as NSString
        let items = itemRx.matches(in: xml, range: NSRange(location: 0, length: ns.length))
        var out: [(String, String)] = []
        for m in items {
            let body = ns.substring(with: m.range(at: 1))
            let bns = body as NSString
            let brange = NSRange(location: 0, length: bns.length)
            guard let tm = titleRx.firstMatch(in: body, range: brange) else { continue }
            let rawT = bns.substring(with: tm.range(at: 1))
                .replacingOccurrences(of: "<![CDATA[", with: "")
                .replacingOccurrences(of: "]]>", with: "")
            let title = stripHTML(rawT)
            guard !title.isEmpty else { continue }
            var snippet = ""
            if let dm = descRx.firstMatch(in: body, range: brange) {
                let rawD = bns.substring(with: dm.range(at: 1))
                    .replacingOccurrences(of: "<![CDATA[", with: "")
                    .replacingOccurrences(of: "]]>", with: "")
                snippet = String(stripHTML(rawD).prefix(140))
                if snippet == title { snippet = "" }
            }
            out.append((title, snippet))
            if out.count >= limit { break }
        }
        return out
    }

    nonisolated static func extractSearchResults(
        fromHTML html: String,
        limit: Int = 5
    ) -> [(title: String, snippet: String)] {
        guard let h3Regex = try? NSRegularExpression(pattern: "<h3[^>]*>(.*?)</h3>", options: [.dotMatchesLineSeparators]) else {
            return []
        }
        let ns = html as NSString
        let matches = h3Regex.matches(in: html, range: NSRange(location: 0, length: ns.length))
        var out: [(String, String)] = []
        for m in matches {
            guard m.numberOfRanges >= 2 else { continue }
            let rawTitle = ns.substring(with: m.range(at: 1))
            let title = stripHTML(rawTitle)
            if title.isEmpty || title.contains("扫码下载") || title.count < 4 { continue }
            let afterStart = m.range.location + m.range.length
            let afterLen = min(1600, max(0, ns.length - afterStart))
            let afterHTML = afterLen > 0 ? ns.substring(with: NSRange(location: afterStart, length: afterLen)) : ""
            let snippetRaw = stripHTML(afterHTML)
            let snippet = String(snippetRaw.prefix(160))
            out.append((title, snippet))
            if out.count >= limit { break }
        }
        return out
    }

    nonisolated static func stripHTML(_ s: String) -> String {
        var cleaned = s
        for pattern in ["<script[^>]*>.*?</script>", "<style[^>]*>.*?</style>", "<[^>]+>", "<[^>]*$"] {
            if let rx = try? NSRegularExpression(pattern: pattern, options: [.dotMatchesLineSeparators, .caseInsensitive]) {
                cleaned = rx.stringByReplacingMatches(
                    in: cleaned,
                    range: NSRange(location: 0, length: (cleaned as NSString).length),
                    withTemplate: " "
                )
            }
        }
        cleaned = cleaned
            .replacingOccurrences(of: "&nbsp;", with: " ")
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
        return cleaned.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    private func smoothMove(
        to target: CGPoint,
        speed: String,
        overlay: SkyOverlayController?
    ) async {
        let cur = CGEvent(source: nil)?.location ?? target
        let dist = hypot(target.x - cur.x, target.y - cur.y)
        if speed == "fast" || dist < 4.0 {
            postMouseMove(to: target, dx: target.x - cur.x, dy: target.y - cur.y)
            overlay?.moveCursor(to: target)
            return
        }
        // Skydive-style balanced (600 pts/s log-paced) vs deliberate pacing.
        let durationSec: Double
        if speed == "deliberate" {
            durationSec = min(0.45, max(0.16, dist / 350.0))
        } else {
            durationSec = min(0.28, max(0.08, log2(1.0 + dist / 600.0) * 0.22))
        }
        let steps = max(4, Int((durationSec / 0.012).rounded()))
        var prev = cur
        for i in 1...steps {
            if isAborted { return }
            let t = Double(i) / Double(steps)
            // Smoothstep ease-in-out.
            let e = t * t * (3.0 - 2.0 * t)
            let pt = CGPoint(
                x: cur.x + (target.x - cur.x) * e,
                y: cur.y + (target.y - cur.y) * e
            )
            postMouseMove(to: pt, dx: pt.x - prev.x, dy: pt.y - prev.y)
            overlay?.moveCursor(to: pt)
            prev = pt
            try? await Task.sleep(nanoseconds: 12_000_000)
        }
    }

    private func postMouseMove(to point: CGPoint, dx: Double, dy: Double) {
        guard let ev = CGEvent(
            mouseEventSource: nil,
            mouseType: .mouseMoved,
            mouseCursorPosition: point,
            mouseButton: .left
        ) else { return }
        ev.setIntegerValueField(.mouseEventDeltaX, value: Int64(dx.rounded()))
        ev.setIntegerValueField(.mouseEventDeltaY, value: Int64(dy.rounded()))
        ev.setIntegerValueField(.eventSourceUserData, value: kSkySyntheticEventTag)
        ev.post(tap: .cghidEventTap)
    }

    private func postMouse(
        _ type: CGEventType,
        at point: CGPoint,
        button: CGMouseButton,
        clickState: Int64
    ) {
        guard let ev = CGEvent(
            mouseEventSource: nil,
            mouseType: type,
            mouseCursorPosition: point,
            mouseButton: button
        ) else { return }
        ev.setIntegerValueField(.mouseEventClickState, value: clickState)
        ev.setIntegerValueField(.eventSourceUserData, value: kSkySyntheticEventTag)
        ev.post(tap: .cghidEventTap)
    }

    /// Reliable macOS text injection working across ALL native, browser, Electron,
    /// Terminal, and Chinese Pinyin IME contexts via atomic clipboard Cmd+V paste
    /// with full pasteboard backup & restore (avoids `CGEventKeyboardSetUnicodeString`
    /// multi-char drops and virtualKey=0 IME garbling).
    private func typeTextReliably(_ text: String) async throws {
        guard !isAborted else { return }
        let pb = NSPasteboard.general
        // Snapshot existing pasteboard items so we never clobber the user's clipboard.
        var savedItems: [[NSPasteboard.PasteboardType: Data]] = []
        if let items = pb.pasteboardItems {
            for item in items {
                var dict: [NSPasteboard.PasteboardType: Data] = [:]
                for t in item.types {
                    if let d = item.data(forType: t) {
                        dict[t] = d
                    }
                }
                if !dict.isEmpty {
                    savedItems.append(dict)
                }
            }
        }

        pb.clearContents()
        pb.setString(text, forType: .string)
        let pasteChangeCount = pb.changeCount
        try? await Task.sleep(nanoseconds: 25_000_000)
        await postKeyPress("v", flags: .maskCommand)
        try? await Task.sleep(nanoseconds: 160_000_000)

        // Restore user's clipboard only if nothing else changed it during paste.
        if pb.changeCount == pasteChangeCount {
            pb.clearContents()
            if !savedItems.isEmpty {
                let restored: [NSPasteboardItem] = savedItems.map { dict in
                    let item = NSPasteboardItem()
                    for (t, d) in dict {
                        item.setData(d, forType: t)
                    }
                    return item
                }
                pb.writeObjects(restored)
            }
        }
    }

    private func postHotkey(_ combo: String) async {
        let parts = combo.lowercased().split(separator: "+").map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        var flags: CGEventFlags = []
        var keyName = ""
        for p in parts {
            switch p {
            case "cmd", "command", "meta", "super": flags.insert(.maskCommand)
            case "shift": flags.insert(.maskShift)
            case "opt", "option", "alt": flags.insert(.maskAlternate)
            case "ctrl", "control": flags.insert(.maskControl)
            default: keyName = p
            }
        }
        if !keyName.isEmpty {
            await postKeyPress(keyName, flags: flags)
        }
    }

    private func postKeyPress(_ key: String, flags: CGEventFlags) async {
        guard let code = Self.virtualKeyCode(for: key.lowercased()) else { return }
        if let down = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true),
           let up = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false) {
            down.flags = flags
            up.flags = flags
            down.setIntegerValueField(.eventSourceUserData, value: kSkySyntheticEventTag)
            up.setIntegerValueField(.eventSourceUserData, value: kSkySyntheticEventTag)
            down.post(tap: .cghidEventTap)
            try? await Task.sleep(nanoseconds: 18_000_000)
            up.post(tap: .cghidEventTap)
            try? await Task.sleep(nanoseconds: 55_000_000)
        }
    }

    nonisolated static func virtualKeyCode(for key: String) -> CGKeyCode? {
        switch key {
        case "return", "enter": return CGKeyCode(kVK_Return)
        case "tab": return CGKeyCode(kVK_Tab)
        case "space": return CGKeyCode(kVK_Space)
        case "delete", "backspace": return CGKeyCode(kVK_Delete)
        case "forwarddelete": return CGKeyCode(kVK_ForwardDelete)
        case "escape", "esc": return CGKeyCode(kVK_Escape)
        case "left": return CGKeyCode(kVK_LeftArrow)
        case "right": return CGKeyCode(kVK_RightArrow)
        case "down": return CGKeyCode(kVK_DownArrow)
        case "up": return CGKeyCode(kVK_UpArrow)
        case "home": return CGKeyCode(kVK_Home)
        case "end": return CGKeyCode(kVK_End)
        case "pageup": return CGKeyCode(kVK_PageUp)
        case "pagedown": return CGKeyCode(kVK_PageDown)
        case "f1": return CGKeyCode(kVK_F1)
        case "f2": return CGKeyCode(kVK_F2)
        case "f3": return CGKeyCode(kVK_F3)
        case "f4": return CGKeyCode(kVK_F4)
        case "f5": return CGKeyCode(kVK_F5)
        case "f6": return CGKeyCode(kVK_F6)
        case "f7": return CGKeyCode(kVK_F7)
        case "f8": return CGKeyCode(kVK_F8)
        case "f9": return CGKeyCode(kVK_F9)
        case "f10": return CGKeyCode(kVK_F10)
        case "f11": return CGKeyCode(kVK_F11)
        case "f12": return CGKeyCode(kVK_F12)
        case "a": return CGKeyCode(kVK_ANSI_A)
        case "b": return CGKeyCode(kVK_ANSI_B)
        case "c": return CGKeyCode(kVK_ANSI_C)
        case "d": return CGKeyCode(kVK_ANSI_D)
        case "e": return CGKeyCode(kVK_ANSI_E)
        case "f": return CGKeyCode(kVK_ANSI_F)
        case "g": return CGKeyCode(kVK_ANSI_G)
        case "h": return CGKeyCode(kVK_ANSI_H)
        case "i": return CGKeyCode(kVK_ANSI_I)
        case "j": return CGKeyCode(kVK_ANSI_J)
        case "k": return CGKeyCode(kVK_ANSI_K)
        case "l": return CGKeyCode(kVK_ANSI_L)
        case "m": return CGKeyCode(kVK_ANSI_M)
        case "n": return CGKeyCode(kVK_ANSI_N)
        case "o": return CGKeyCode(kVK_ANSI_O)
        case "p": return CGKeyCode(kVK_ANSI_P)
        case "q": return CGKeyCode(kVK_ANSI_Q)
        case "r": return CGKeyCode(kVK_ANSI_R)
        case "s": return CGKeyCode(kVK_ANSI_S)
        case "t": return CGKeyCode(kVK_ANSI_T)
        case "u": return CGKeyCode(kVK_ANSI_U)
        case "v": return CGKeyCode(kVK_ANSI_V)
        case "w": return CGKeyCode(kVK_ANSI_W)
        case "x": return CGKeyCode(kVK_ANSI_X)
        case "y": return CGKeyCode(kVK_ANSI_Y)
        case "z": return CGKeyCode(kVK_ANSI_Z)
        case "0": return CGKeyCode(kVK_ANSI_0)
        case "1": return CGKeyCode(kVK_ANSI_1)
        case "2": return CGKeyCode(kVK_ANSI_2)
        case "3": return CGKeyCode(kVK_ANSI_3)
        case "4": return CGKeyCode(kVK_ANSI_4)
        case "5": return CGKeyCode(kVK_ANSI_5)
        case "6": return CGKeyCode(kVK_ANSI_6)
        case "7": return CGKeyCode(kVK_ANSI_7)
        case "8": return CGKeyCode(kVK_ANSI_8)
        case "9": return CGKeyCode(kVK_ANSI_9)
        case "-": return CGKeyCode(kVK_ANSI_Minus)
        case "=": return CGKeyCode(kVK_ANSI_Equal)
        case "[": return CGKeyCode(kVK_ANSI_LeftBracket)
        case "]": return CGKeyCode(kVK_ANSI_RightBracket)
        case ";": return CGKeyCode(kVK_ANSI_Semicolon)
        case "'": return CGKeyCode(kVK_ANSI_Quote)
        case "\\": return CGKeyCode(kVK_ANSI_Backslash)
        case "`": return CGKeyCode(kVK_ANSI_Grave)
        case "/": return CGKeyCode(kVK_ANSI_Slash)
        case ".": return CGKeyCode(kVK_ANSI_Period)
        case ",": return CGKeyCode(kVK_ANSI_Comma)
        default: return nil
        }
    }
}
