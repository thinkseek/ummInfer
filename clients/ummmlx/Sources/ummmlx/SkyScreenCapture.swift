// SPDX-License-Identifier: Apache-2.0
// Native macOS ScreenCaptureKit continuous screen watcher + AX/SecureInput
// metadata collector for ummInfer Sky (PR #1 `visual_shared` live video feed).

import AppKit
import ApplicationServices
import Carbon.HIToolbox
import CoreGraphics
import Foundation
import ScreenCaptureKit

struct SkyScreenFrame: Sendable {
    let jpegData: Data
    let logicalWidth: Int
    let logicalHeight: Int
    let cursorX: Double
    let cursorY: Double
    let frontApp: String
    let windowTitle: String
    let focusedRole: String
    let axElements: String
    let secureInput: Bool
    let frameSeq: Int
}

enum SkyScreenCaptureError: LocalizedError {
    case noDisplay
    case permissionDenied
    case encodeFailed

    var errorDescription: String? {
        switch self {
        case .noDisplay:
            return "No active display found for screen capture."
        case .permissionDenied:
            return "Screen Recording permission is required. Enable ummmlx in System Settings > Privacy & Security > Screen & System Audio Recording."
        case .encodeFailed:
            return "Failed to encode captured screen frame to JPEG."
        }
    }
}

struct SkyActionVisualDiff: Equatable, Sendable {
    let screenChanged: Bool
    let changedCells: Int
    let changedTiles: Int
    let globalMAD: Double
    let maxTileMAD: Double
    let frontAppChanged: Bool
    let windowTitleChanged: Bool
}

struct SkyActionBaseline: Sendable {
    let fineLuma: [UInt8]
    let coarseLuma: [UInt8]
    let frontApp: String
    let windowTitle: String
}

/// Captures live macOS screen frames via ScreenCaptureKit (excluding ummmlx's
/// own windows and Sky overlay) plus frontmost app, Accessibility focus role,
/// cursor location, and Carbon Secure Input status.
@MainActor
final class SkyScreenCapture {
    private var timerTask: Task<Void, Never>?
    private var frameSeq: Int = 0
    private var lastLumaGrid: [UInt8] = []
    private var lastFineLumaGrid: [UInt8] = []
    private var lastFrontApp: String = ""
    private var lastWindowTitle: String = ""
    private var lastSentAt: Date = .distantPast
    private static var enhancedAxPIDs: Set<pid_t> = []

    var isRunning: Bool { timerTask != nil }

    static func hasScreenRecordingPermission() -> Bool {
        CGPreflightScreenCaptureAccess()
    }

    static func requestScreenRecordingPermission() -> Bool {
        CGRequestScreenCaptureAccess()
    }

    func start(
        intervalSeconds: Double = 1.0,
        maxWidth: Int = 1024,
        jpegQuality: CGFloat = 0.78,
        onFrame: @escaping @MainActor (SkyScreenFrame) -> Void,
        onError: @escaping @MainActor (String) -> Void
    ) {
        stop()
        frameSeq = 0
        lastLumaGrid = []
        lastFineLumaGrid = []
        lastFrontApp = ""
        lastWindowTitle = ""
        lastSentAt = .distantPast

        timerTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { break }
                // Never call SCShareableContent in a loop without Screen Recording
                // access — macOS shows a modal system alert on every denied call.
                guard Self.hasScreenRecordingPermission() else {
                    try? await Task.sleep(nanoseconds: 2_000_000_000)
                    continue
                }
                do {
                    if let frame = try await self.captureSingleFrame(
                        maxWidth: maxWidth,
                        jpegQuality: jpegQuality,
                        skipIfUnchanged: true
                    ) {
                        onFrame(frame)
                    }
                } catch SkyScreenCaptureError.permissionDenied {
                    onError(SkyScreenCaptureError.permissionDenied.localizedDescription)
                    // Stop polling SCShareableContent so macOS never spams popups.
                    break
                } catch {
                    onError(error.localizedDescription)
                    try? await Task.sleep(nanoseconds: 1_500_000_000)
                }
                let ns = UInt64(max(0.35, intervalSeconds) * 1_000_000_000.0)
                try? await Task.sleep(nanoseconds: ns)
            }
        }
    }

    func stop() {
        timerTask?.cancel()
        timerTask = nil
    }

    /// Captures one fresh screen frame immediately (used both by the continuous
    /// watcher loop and after executing a `computer.commands` batch).
    func captureSingleFrame(
        maxWidth: Int = 1024,
        jpegQuality: CGFloat = 0.78,
        skipIfUnchanged: Bool = false
    ) async throws -> SkyScreenFrame? {
        let content: SCShareableContent
        do {
            content = try await SCShareableContent.excludingDesktopWindows(
                false,
                onScreenWindowsOnly: true
            )
        } catch {
            throw SkyScreenCaptureError.permissionDenied
        }

        guard let display = content.displays.first else {
            throw SkyScreenCaptureError.noDisplay
        }

        // Exclude our own app windows & Sky transparent overlay so the VLM
        // never gets confused by its own UI or virtual cursor!
        let myPID = ProcessInfo.processInfo.processIdentifier
        let excludedWindows = content.windows.filter {
            $0.owningApplication?.processID == myPID
        }
        let filter = SCContentFilter(
            display: display,
            excludingWindows: excludedWindows
        )

        let logicalW = Int(display.width)
        let logicalH = Int(display.height)
        let scale = logicalW > maxWidth ? Double(maxWidth) / Double(logicalW) : 1.0
        let outW = max(320, Int((Double(logicalW) * scale).rounded()) & ~1)
        let outH = max(180, Int((Double(logicalH) * scale).rounded()) & ~1)

        let config = SCStreamConfiguration()
        config.width = outW
        config.height = outH
        config.showsCursor = true
        config.pixelFormat = kCVPixelFormatType_32BGRA

        let cgImage = try await SCScreenshotManager.captureImage(
            contentFilter: filter,
            configuration: config
        )

        let luma = Self.computePerceptualLumaGrid(cgImage, width: 64, height: 36)
        let fineLuma = Self.computePerceptualLumaGrid(cgImage, width: 128, height: 72)
        let meta = Self.readSystemContext()
        let now = Date()
        if skipIfUnchanged && !lastLumaGrid.isEmpty && lastLumaGrid.count == luma.count {
            let diff = Self.lumaChangeStats(lastLumaGrid, luma)
            let contextChanged =
                meta.frontApp != lastFrontApp ||
                meta.windowTitle != lastWindowTitle
            let minCooldown: TimeInterval = contextChanged ? 0.8 : 2.0
            if now.timeIntervalSince(lastSentAt) < minCooldown {
                return nil
            }
            // Ignore single-tile cursor blinks / spinners / clock ticks (1-2 tiles);
            // emit immediately on app/window switch, broad visual change, or >= 3
            // changed tiles (dialog, canvas stroke, form edit, page navigation).
            if !contextChanged && diff.globalMAD < 2.8 &&
                !(diff.changedTiles >= 3 && diff.maxTileMAD >= 10.0) {
                return nil
            }
        }

        // Stamp ultra-lightweight top/left logical coordinate ruler ticks onto
        // the VLM JPEG copy (< 0.5 ms) so Inkling-2-Mini grounds canvas/web
        // click & drag coordinates to exact logical screen points.
        let vlmImage = Self.overlayCoordinateRuler(
            cgImage,
            logicalWidth: logicalW,
            logicalHeight: logicalH
        ) ?? cgImage
        let bitmap = NSBitmapImageRep(cgImage: vlmImage)
        guard let jpeg = bitmap.representation(
            using: .jpeg,
            properties: [.compressionFactor: jpegQuality]
        ) else {
            throw SkyScreenCaptureError.encodeFailed
        }

        lastLumaGrid = luma
        lastFineLumaGrid = fineLuma
        lastFrontApp = meta.frontApp
        lastWindowTitle = meta.windowTitle
        lastSentAt = now
        frameSeq += 1

        return SkyScreenFrame(
            jpegData: jpeg,
            logicalWidth: logicalW,
            logicalHeight: logicalH,
            cursorX: meta.cursorX,
            cursorY: meta.cursorY,
            frontApp: meta.frontApp,
            windowTitle: meta.windowTitle,
            focusedRole: meta.focusedRole,
            axElements: meta.axElements,
            secureInput: meta.secureInput,
            frameSeq: frameSeq
        )
    }

    /// Snapshots current screen luma + app/title right BEFORE executing a desktop
    /// action batch so post-action pixel-change verification is 100% grounded!
    func captureActionBaseline() async -> SkyActionBaseline {
        if lastFineLumaGrid.isEmpty && Self.hasScreenRecordingPermission() {
            _ = try? await captureSingleFrame(skipIfUnchanged: false)
        }
        return SkyActionBaseline(
            fineLuma: lastFineLumaGrid,
            coarseLuma: lastLumaGrid,
            frontApp: lastFrontApp,
            windowTitle: lastWindowTitle
        )
    }

    /// Computes exact ground-truth visual change between pre-action and post-action
    /// frames. Uses a 128x72 fine grid (sensitive even to thin 2px canvas pencil
    /// strokes while filtering cursor-only motion <= 6 changed cells!).
    nonisolated static func evaluateActionVisualDiff(
        beforeFine: [UInt8],
        afterFine: [UInt8],
        beforeCoarse: [UInt8],
        afterCoarse: [UInt8],
        beforeApp: String,
        afterApp: String,
        beforeTitle: String,
        afterTitle: String
    ) -> SkyActionVisualDiff {
        let appChanged = !beforeApp.isEmpty && beforeApp != afterApp
        let titleChanged = !beforeTitle.isEmpty && beforeTitle != afterTitle
        let coarse = lumaChangeStats(beforeCoarse, afterCoarse)
        let n = min(beforeFine.count, afterFine.count)
        guard n > 0 else {
            return SkyActionVisualDiff(
                screenChanged: true,
                changedCells: 0,
                changedTiles: coarse.changedTiles,
                globalMAD: coarse.globalMAD,
                maxTileMAD: coarse.maxTileMAD,
                frontAppChanged: appChanged,
                windowTitleChanged: titleChanged
            )
        }
        var changedCells = 0
        for i in 0..<n {
            if abs(Int(beforeFine[i]) - Int(afterFine[i])) >= 6 {
                changedCells += 1
            }
        }
        // Moving the mouse cursor alone shifts ~2-4 cells (old + new pointer).
        // Any real click effect, menu, text typed, scroll, or 2px canvas stroke
        // alters >= 8 fine cells, >= 1 coarse tile, or app/window context.
        let visualHit = appChanged || titleChanged ||
            changedCells >= 8 ||
            coarse.globalMAD >= 0.8 ||
            (coarse.changedTiles >= 1 && coarse.maxTileMAD >= 6.0)
        return SkyActionVisualDiff(
            screenChanged: visualHit,
            changedCells: changedCells,
            changedTiles: coarse.changedTiles,
            globalMAD: coarse.globalMAD,
            maxTileMAD: coarse.maxTileMAD,
            frontAppChanged: appChanged,
            windowTitleChanged: titleChanged
        )
    }

    /// Adaptive fast post-action capture: instead of a fixed 1.1 s blind sleep
    /// after `open_app`/`open_url`, polls every 110 ms up to ~840 ms and
    /// returns immediately as soon as the app/window or visual pixels settle,
    /// along with exact ground-truth before-vs-after `SkyActionVisualDiff`!
    func captureSettledFrameAfterAction(
        launchedAppOrURL: Bool,
        baseline: SkyActionBaseline? = nil,
        maxWidth: Int = 1024,
        jpegQuality: CGFloat = 0.78
    ) async -> (frame: SkyScreenFrame?, diff: SkyActionVisualDiff?) {
        guard Self.hasScreenRecordingPermission() else { return (nil, nil) }
        let baseFine = baseline?.fineLuma ?? lastFineLumaGrid
        let baseCoarse = baseline?.coarseLuma ?? lastLumaGrid
        let baseApp = baseline?.frontApp ?? lastFrontApp
        let baseTitle = baseline?.windowTitle ?? lastWindowTitle

        func wrap(_ frame: SkyScreenFrame?) -> (SkyScreenFrame?, SkyActionVisualDiff?) {
            guard let frame else { return (nil, nil) }
            let diff = Self.evaluateActionVisualDiff(
                beforeFine: baseFine,
                afterFine: lastFineLumaGrid,
                beforeCoarse: baseCoarse,
                afterCoarse: lastLumaGrid,
                beforeApp: baseApp,
                afterApp: frame.frontApp,
                beforeTitle: baseTitle,
                afterTitle: frame.windowTitle
            )
            return (frame, diff)
        }

        if !launchedAppOrURL {
            try? await Task.sleep(nanoseconds: 100_000_000)
            let frame = try? await captureSingleFrame(
                maxWidth: maxWidth,
                jpegQuality: jpegQuality,
                skipIfUnchanged: false
            )
            return wrap(frame)
        }
        // Poll up to 7 times (~840 ms max), returning immediately once the new
        // window/page visibly renders!
        for attempt in 0..<7 {
            try? await Task.sleep(nanoseconds: attempt == 0 ? 180_000_000 : 110_000_000)
            guard let frame = try? await captureSingleFrame(
                maxWidth: maxWidth,
                jpegQuality: jpegQuality,
                skipIfUnchanged: false
            ) else {
                continue
            }
            if attempt >= 6 {
                return wrap(frame)
            }
            let ctxChanged = frame.frontApp != baseApp || frame.windowTitle != baseTitle
            let pxChanged: Bool
            if !baseCoarse.isEmpty && baseCoarse.count == lastLumaGrid.count {
                let d = Self.lumaChangeStats(baseCoarse, lastLumaGrid)
                pxChanged = d.globalMAD >= 2.2 || (d.changedTiles >= 3 && d.maxTileMAD >= 10.0)
            } else {
                pxChanged = true
            }
            if ctxChanged || pxChanged {
                // Brief 90 ms settle after first paint so web fonts/toolbars appear.
                try? await Task.sleep(nanoseconds: 90_000_000)
                let settled = (try? await captureSingleFrame(
                    maxWidth: maxWidth,
                    jpegQuality: jpegQuality,
                    skipIfUnchanged: false
                )) ?? frame
                return wrap(settled)
            }
        }
        let finalFrame = try? await captureSingleFrame(
            maxWidth: maxWidth,
            jpegQuality: jpegQuality,
            skipIfUnchanged: false
        )
        return wrap(finalFrame)
    }

    /// Renders compact semi-transparent logical coordinate ticks along the top
    /// and left borders of the screenshot copy sent to the VLM (never shown on
    /// the user's real display). Enables accurate click/drag grounding on
    /// HTML5 canvases and web apps where AX DOM coordinates are sparse.
    nonisolated static func overlayCoordinateRuler(
        _ image: CGImage,
        logicalWidth: Int,
        logicalHeight: Int
    ) -> CGImage? {
        let w = image.width
        let h = image.height
        guard w >= 320, h >= 180, logicalWidth > 0, logicalHeight > 0 else {
            return nil
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))

        let scaleX = CGFloat(w) / CGFloat(logicalWidth)
        let scaleY = CGFloat(h) / CGFloat(logicalHeight)
        let stepX = logicalWidth >= 2000 ? 400 : 200
        let stepY = logicalHeight >= 1200 ? 200 : 150

        let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = nsCtx
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 9.5, weight: .bold),
            .foregroundColor: NSColor(calibratedWhite: 1.0, alpha: 0.92),
        ]

        // Top X-axis ticks (AppKit y=h is top of CGContext).
        var xVal = stepX
        while xVal < logicalWidth - 40 {
            let px = CGFloat(xVal) * scaleX
            ctx.setFillColor(CGColor(red: 0.06, green: 0.09, blue: 0.14, alpha: 0.68))
            ctx.fill(CGRect(x: px - 14, y: CGFloat(h) - 14, width: 30, height: 13))
            ctx.setStrokeColor(CGColor(red: 0.35, green: 0.85, blue: 1.0, alpha: 0.72))
            ctx.setLineWidth(1.0)
            ctx.move(to: CGPoint(x: px, y: CGFloat(h)))
            ctx.addLine(to: CGPoint(x: px, y: CGFloat(h) - 16))
            ctx.strokePath()
            let label = NSString(string: "\(xVal)")
            label.draw(at: NSPoint(x: px - 12, y: CGFloat(h) - 13), withAttributes: attrs)
            xVal += stepX
        }

        // Left Y-axis ticks (logical Y=0 is top -> CGContext y = h - yVal*scaleY).
        var yVal = stepY
        while yVal < logicalHeight - 30 {
            let py = CGFloat(h) - CGFloat(yVal) * scaleY
            ctx.setFillColor(CGColor(red: 0.06, green: 0.09, blue: 0.14, alpha: 0.68))
            ctx.fill(CGRect(x: 1, y: py - 6, width: 30, height: 12))
            ctx.setStrokeColor(CGColor(red: 0.35, green: 0.85, blue: 1.0, alpha: 0.72))
            ctx.setLineWidth(1.0)
            ctx.move(to: CGPoint(x: 0, y: py))
            ctx.addLine(to: CGPoint(x: 10, y: py))
            ctx.strokePath()
            let label = NSString(string: "\(yVal)")
            label.draw(at: NSPoint(x: 3, y: py - 6), withAttributes: attrs)
            yVal += stepY
        }

        NSGraphicsContext.restoreGraphicsState()
        return ctx.makeImage()
    }

    private struct SystemContext {
        let cursorX: Double
        let cursorY: Double
        let frontApp: String
        let windowTitle: String
        let focusedRole: String
        let axElements: String
        let secureInput: Bool
    }

    private static let interactiveAxRoles: Set<String> = [
        "AXButton", "AXTextField", "AXTextArea", "AXLink",
        "AXTab", "AXCheckBox", "AXPopUpButton", "AXMenuItem",
        "AXRadioButton", "AXSearchField", "AXComboBox", "AXWebArea"
    ]

    /// Bounded BFS over the frontmost window's Accessibility tree (< 3 ms):
    /// walks up to depth 9 so Chromium/Safari/Electron web DOM buttons & inputs
    /// inside AXWebArea are extracted with exact logical (x,y) coordinates,
    /// deduplicated and capped to ~360 chars to keep 8K visual prefill ultra-fast!
    private static func collectVisibleAxElements(
        window: AXUIElement,
        maxItems: Int = 18,
        maxVisited: Int = 360
    ) -> String {
        var queue: [(AXUIElement, Int)] = [(window, 0)]
        var qIdx = 0
        var items: [String] = []
        var seenKeys = Set<String>()
        var totalChars = 0
        var visited = 0

        while qIdx < queue.count && items.count < maxItems && totalChars < 360 && visited < maxVisited {
            let (elem, depth) = queue[qIdx]
            qIdx += 1
            visited += 1

            var roleRef: CFTypeRef?
            let role = (AXUIElementCopyAttributeValue(elem, kAXRoleAttribute as CFString, &roleRef) == .success)
                ? (roleRef as? String ?? "")
                : ""

            if role == "AXSecureTextField" {
                continue
            }

            if interactiveAxRoles.contains(role) && role != "AXWebArea" {
                var posRef: CFTypeRef?
                var sizeRef: CFTypeRef?
                var pos = CGPoint.zero
                var sz = CGSize.zero
                let hasPos = AXUIElementCopyAttributeValue(elem, kAXPositionAttribute as CFString, &posRef) == .success
                    && posRef != nil
                    && AXValueGetValue(posRef as! AXValue, .cgPoint, &pos)
                let hasSz = AXUIElementCopyAttributeValue(elem, kAXSizeAttribute as CFString, &sizeRef) == .success
                    && sizeRef != nil
                    && AXValueGetValue(sizeRef as! AXValue, .cgSize, &sz)
                if hasPos && hasSz && sz.width >= 6 && sz.height >= 6 {
                    let cx = Int((pos.x + sz.width * 0.5).rounded())
                    let cy = Int((pos.y + sz.height * 0.5).rounded())
                    // Skip tiny macOS window traffic-light close/minimize buttons
                    // near top-left so models never accidentally close windows.
                    let isTrafficLight = (cx < 95 && cy < 95 && sz.width <= 26 && sz.height <= 26)
                    if !isTrafficLight {
                        var label = ""
                        for attr in [kAXTitleAttribute, kAXDescriptionAttribute, kAXPlaceholderValueAttribute] {
                            var ref: CFTypeRef?
                            if AXUIElementCopyAttributeValue(elem, attr as CFString, &ref) == .success,
                               let s = ref as? String {
                                let clean = s.trimmingCharacters(in: .whitespacesAndNewlines)
                                if !clean.isEmpty {
                                    label = String(clean.prefix(24))
                                        .replacingOccurrences(of: "\"", with: "'")
                                        .replacingOccurrences(of: "\n", with: " ")
                                    break
                                }
                            }
                        }
                        let shortRole = role.hasPrefix("AX") ? String(role.dropFirst(2)) : role
                        let entry: String?
                        if !label.isEmpty {
                            entry = "\(shortRole) \"\(label)\" (\(cx),\(cy))"
                        } else if role == "AXTextField" || role == "AXSearchField" || role == "AXTextArea" {
                            entry = "\(shortRole) (\(cx),\(cy))"
                        } else {
                            entry = nil
                        }
                        if let e = entry {
                            let dedupKey = "\(shortRole)|\(label)|\(cx / 20)|\(cy / 20)"
                            if seenKeys.insert(dedupKey).inserted {
                                items.append(e)
                                totalChars += e.count + 2
                            }
                        }
                    }
                }
            }

            if depth < 9 {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(elem, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement] {
                    for child in children.prefix(36) {
                        if queue.count >= maxVisited * 2 { break }
                        queue.append((child, depth + 1))
                    }
                }
            }
        }
        return items.joined(separator: "; ")
    }

    /// Finds the topmost visible non-`ummmlx` normal application window on screen
    /// so metadata & AX coordinates match the actual desktop shown in screenshots
    /// (since `ummmlx`'s own windows are excluded from ScreenCaptureKit).
    static func resolveTopmostExternalApp() -> (pid: pid_t, name: String)? {
        let myPID = ProcessInfo.processInfo.processIdentifier
        if let front = NSWorkspace.shared.frontmostApplication,
           front.processIdentifier != myPID {
            return (front.processIdentifier, front.localizedName ?? "")
        }
        guard let list = CGWindowListCopyWindowInfo(
            [.optionOnScreenOnly, .excludeDesktopElements],
            kCGNullWindowID
        ) as? [[String: Any]] else {
            return nil
        }
        let skipNames: Set<String> = [
            "Window Server", "Dock", "Control Center", "Notification Center",
            "SystemUIServer", "Spotlight", "Wallpaper"
        ]
        for info in list {
            let layer = (info[kCGWindowLayer as String] as? NSNumber)?.intValue ?? -1
            if layer != 0 { continue }
            guard let pidNum = info[kCGWindowOwnerPID as String] as? NSNumber else { continue }
            let pid = pid_t(pidNum.int32Value)
            if pid == myPID || pid <= 0 { continue }
            let owner = (info[kCGWindowOwnerName as String] as? String) ?? ""
            if skipNames.contains(owner) { continue }
            if let bounds = info[kCGWindowBounds as String] as? [String: Any],
               let w = (bounds["Width"] as? NSNumber)?.doubleValue,
               let h = (bounds["Height"] as? NSNumber)?.doubleValue,
               w >= 80, h >= 60 {
                let appName = NSRunningApplication(processIdentifier: pid)?.localizedName ?? owner
                return (pid, appName)
            }
        }
        return nil
    }

    private static func readSystemContext() -> SystemContext {
        let loc = CGEvent(source: nil)?.location ?? .zero
        let myPID = ProcessInfo.processInfo.processIdentifier
        let front = NSWorkspace.shared.frontmostApplication
        let resolvedTarget = Self.resolveTopmostExternalApp()
        let targetPID: pid_t? = resolvedTarget?.pid ?? front?.processIdentifier
        let appName = resolvedTarget?.name ?? front?.localizedName ?? ""

        var focusedRole = ""
        var windowTitle = ""
        var axElements = ""
        if AXIsProcessTrusted() {
            if front?.processIdentifier != myPID {
                let sysWide = AXUIElementCreateSystemWide()
                var focusedObj: CFTypeRef?
                if AXUIElementCopyAttributeValue(
                    sysWide,
                    kAXFocusedUIElementAttribute as CFString,
                    &focusedObj
                ) == .success, let focused = focusedObj {
                    let axElem = focused as! AXUIElement
                    var roleVal: CFTypeRef?
                    if AXUIElementCopyAttributeValue(
                        axElem,
                        kAXRoleAttribute as CFString,
                        &roleVal
                    ) == .success, let roleStr = roleVal as? String {
                        focusedRole = roleStr
                    }
                }
            }
            if let pid = targetPID, pid != myPID {
                let appElem = AXUIElementCreateApplication(pid)
                // Enable Chromium/Electron web-DOM Accessibility once per PID so
                // webpage buttons, toolbars, and inputs expose exact (x,y) coords!
                if !enhancedAxPIDs.contains(pid) {
                    enhancedAxPIDs.insert(pid)
                    _ = AXUIElementSetAttributeValue(
                        appElem,
                        "AXEnhancedUserInterface" as CFString,
                        kCFBooleanTrue
                    )
                }
                var winObj: CFTypeRef?
                var winFound = AXUIElementCopyAttributeValue(
                    appElem,
                    kAXFocusedWindowAttribute as CFString,
                    &winObj
                ) == .success && winObj != nil
                if !winFound {
                    var winsObj: CFTypeRef?
                    if AXUIElementCopyAttributeValue(
                        appElem,
                        kAXWindowsAttribute as CFString,
                        &winsObj
                    ) == .success, let wins = winsObj as? [AXUIElement], let first = wins.first {
                        winObj = first
                        winFound = true
                    }
                }
                if winFound, let win = winObj {
                    let winElem = win as! AXUIElement
                    var titleVal: CFTypeRef?
                    if AXUIElementCopyAttributeValue(
                        winElem,
                        kAXTitleAttribute as CFString,
                        &titleVal
                    ) == .success, let t = titleVal as? String {
                        windowTitle = t
                    }
                    axElements = collectVisibleAxElements(window: winElem)
                }
            }
        }

        let secure = IsSecureEventInputEnabled() ||
            focusedRole == "AXSecureTextField" ||
            appName.localizedCaseInsensitiveContains("1Password") ||
            appName.localizedCaseInsensitiveContains("Passwords") ||
            appName.localizedCaseInsensitiveContains("Keychain")

        return SystemContext(
            cursorX: Double(loc.x),
            cursorY: Double(loc.y),
            frontApp: appName,
            windowTitle: windowTitle,
            focusedRole: focusedRole,
            axElements: secure ? "" : axElements,
            secureInput: secure
        )
    }

    /// Perceptual grayscale luma grid for stable visual-change detection
    /// (64x36 coarse for idle watcher, 128x72 fine for post-action stroke verification).
    private static func computePerceptualLumaGrid(
        _ image: CGImage,
        width w: Int = 64,
        height h: Int = 36
    ) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: w * h)
        let cs = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: &buf,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else {
            return []
        }
        ctx.interpolationQuality = .low
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buf
    }

    nonisolated static func lumaChangeStats(
        _ a: [UInt8],
        _ b: [UInt8],
        width: Int = 64,
        height: Int = 36
    ) -> (globalMAD: Double, maxTileMAD: Double, changedTiles: Int) {
        let n = min(a.count, b.count)
        guard n > 0 else { return (255.0, 255.0, 32) }
        var totalSum = 0
        for i in 0..<n {
            totalSum += abs(Int(a[i]) - Int(b[i]))
        }
        let globalMAD = Double(totalSum) / Double(n)
        guard n == width * height else { return (globalMAD, globalMAD, globalMAD >= 10.0 ? 32 : 0) }
        // 8x4 = 32 spatial tiles (8x9 pixels each): count how many tiles changed
        // significantly (>= 10.0 MAD) so single-tile cursors/spinners never spam
        // while real dialogs, page updates, and drawing strokes trigger cleanly.
        let tileW = 8
        let tileH = 9
        var maxTile = 0.0
        var changedTiles = 0
        for ty in 0..<(height / tileH) {
            for tx in 0..<(width / tileW) {
                var tSum = 0
                let y0 = ty * tileH
                let x0 = tx * tileW
                for y in y0..<(y0 + tileH) {
                    let row = y * width
                    for x in x0..<(x0 + tileW) {
                        tSum += abs(Int(a[row + x]) - Int(b[row + x]))
                    }
                }
                let tMAD = Double(tSum) / Double(tileW * tileH)
                if tMAD > maxTile { maxTile = tMAD }
                if tMAD >= 10.0 { changedTiles += 1 }
            }
        }
        return (globalMAD, maxTile, changedTiles)
    }
}
