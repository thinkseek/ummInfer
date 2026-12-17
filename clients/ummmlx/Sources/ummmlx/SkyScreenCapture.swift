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

/// Captures live macOS screen frames via ScreenCaptureKit (excluding ummmlx's
/// own windows and Sky overlay) plus frontmost app, Accessibility focus role,
/// cursor location, and Carbon Secure Input status.
@MainActor
final class SkyScreenCapture {
    private var timerTask: Task<Void, Never>?
    private var frameSeq: Int = 0
    private var lastLumaGrid: [UInt8] = []
    private var lastFrontApp: String = ""
    private var lastWindowTitle: String = ""
    private var lastFocusedRole: String = ""
    private var lastSentAt: Date = .distantPast

    var isRunning: Bool { timerTask != nil }

    static func hasScreenRecordingPermission() -> Bool {
        CGPreflightScreenCaptureAccess()
    }

    static func requestScreenRecordingPermission() -> Bool {
        CGRequestScreenCaptureAccess()
    }

    func start(
        intervalSeconds: Double = 0.7,
        maxWidth: Int = 1024,
        jpegQuality: CGFloat = 0.78,
        onFrame: @escaping @MainActor (SkyScreenFrame) -> Void,
        onError: @escaping @MainActor (String) -> Void
    ) {
        stop()
        frameSeq = 0
        lastLumaGrid = []
        lastFrontApp = ""
        lastWindowTitle = ""
        lastFocusedRole = ""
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

        let luma = Self.computePerceptualLumaGrid(cgImage)
        let meta = Self.readSystemContext()
        let now = Date()
        if skipIfUnchanged && !lastLumaGrid.isEmpty && lastLumaGrid.count == luma.count {
            let diff = Self.lumaChangeStats(lastLumaGrid, luma)
            let contextChanged =
                meta.frontApp != lastFrontApp ||
                meta.windowTitle != lastWindowTitle ||
                meta.focusedRole != lastFocusedRole
            // Emit immediately on ANY real visual change (broad global diff OR
            // localized tile change like typing/dialog/tab switch) or active
            // app/window/focus change. Never spam identical idle frames into 8K KV!
            if !contextChanged && diff.globalMAD < 1.4 && diff.maxTileMAD < 5.0 {
                return nil
            }
        }

        let bitmap = NSBitmapImageRep(cgImage: cgImage)
        guard let jpeg = bitmap.representation(
            using: .jpeg,
            properties: [.compressionFactor: jpegQuality]
        ) else {
            throw SkyScreenCaptureError.encodeFailed
        }

        lastLumaGrid = luma
        lastFrontApp = meta.frontApp
        lastWindowTitle = meta.windowTitle
        lastFocusedRole = meta.focusedRole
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
        "AXRadioButton", "AXSearchField", "AXComboBox"
    ]

    /// Bounded BFS over the frontmost window's Accessibility tree (< 2 ms):
    /// extracts up to `maxItems` interactive UI elements with logical center (x,y).
    private static func collectVisibleAxElements(
        window: AXUIElement,
        maxItems: Int = 24,
        maxVisited: Int = 160
    ) -> String {
        var queue: [(AXUIElement, Int)] = [(window, 0)]
        var qIdx = 0
        var items: [String] = []
        var visited = 0

        while qIdx < queue.count && items.count < maxItems && visited < maxVisited {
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

            if interactiveAxRoles.contains(role) {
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
                if hasPos && hasSz && sz.width >= 4 && sz.height >= 4 {
                    var label = ""
                    for attr in [kAXTitleAttribute, kAXDescriptionAttribute, kAXPlaceholderValueAttribute] {
                        var ref: CFTypeRef?
                        if AXUIElementCopyAttributeValue(elem, attr as CFString, &ref) == .success,
                           let s = ref as? String {
                            let clean = s.trimmingCharacters(in: .whitespacesAndNewlines)
                            if !clean.isEmpty {
                                label = String(clean.prefix(32))
                                    .replacingOccurrences(of: "\"", with: "'")
                                    .replacingOccurrences(of: "\n", with: " ")
                                break
                            }
                        }
                    }
                    let cx = Int((pos.x + sz.width * 0.5).rounded())
                    let cy = Int((pos.y + sz.height * 0.5).rounded())
                    let shortRole = role.hasPrefix("AX") ? String(role.dropFirst(2)) : role
                    if !label.isEmpty {
                        items.append("\(shortRole) \"\(label)\" (\(cx),\(cy))")
                    } else if role == "AXTextField" || role == "AXSearchField" || role == "AXTextArea" {
                        items.append("\(shortRole) (\(cx),\(cy))")
                    }
                }
            }

            if depth < 4 {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(elem, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement] {
                    for child in children.prefix(32) {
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

    /// Perceptual 64x36 grayscale luma grid for stable visual-change detection
    /// (ignores minor menu-bar clock/cursor jitter that defeats exact hashes).
    private static func computePerceptualLumaGrid(_ image: CGImage) -> [UInt8] {
        let w = 64
        let h = 36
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
    ) -> (globalMAD: Double, maxTileMAD: Double) {
        let n = min(a.count, b.count)
        guard n > 0 else { return (255.0, 255.0) }
        var totalSum = 0
        for i in 0..<n {
            totalSum += abs(Int(a[i]) - Int(b[i]))
        }
        let globalMAD = Double(totalSum) / Double(n)
        guard n == width * height else { return (globalMAD, globalMAD) }
        // 8x4 = 32 spatial tiles (8x9 pixels each) so local edits (typing, popups,
        // tab switches) trigger immediately without global blur masking them.
        let tileW = 8
        let tileH = 9
        var maxTile = 0.0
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
            }
        }
        return (globalMAD, maxTile)
    }
}
