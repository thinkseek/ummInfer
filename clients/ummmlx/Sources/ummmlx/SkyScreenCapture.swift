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
    private var lastSentAt: Date = .distantPast

    var isRunning: Bool { timerTask != nil }

    static func hasScreenRecordingPermission() -> Bool {
        CGPreflightScreenCaptureAccess()
    }

    static func requestScreenRecordingPermission() -> Bool {
        CGRequestScreenCaptureAccess()
    }

    func start(
        intervalSeconds: Double = 1.0,
        maxWidth: Int = 800,
        jpegQuality: CGFloat = 0.72,
        onFrame: @escaping @MainActor (SkyScreenFrame) -> Void,
        onError: @escaping @MainActor (String) -> Void
    ) {
        stop()
        frameSeq = 0
        lastLumaGrid = []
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
        maxWidth: Int = 800,
        jpegQuality: CGFloat = 0.72,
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
        let now = Date()
        if skipIfUnchanged && !lastLumaGrid.isEmpty && lastLumaGrid.count == luma.count {
            let mad = Self.lumaMAD(lastLumaGrid, luma)
            if mad < 4.5 && now.timeIntervalSince(lastSentAt) < 15.0 {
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
        lastSentAt = now
        frameSeq += 1

        let meta = Self.readSystemContext()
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

    private static func readSystemContext() -> SystemContext {
        let loc = CGEvent(source: nil)?.location ?? .zero
        let front = NSWorkspace.shared.frontmostApplication
        let appName = front?.localizedName ?? ""

        var focusedRole = ""
        var windowTitle = ""
        var axElements = ""
        if AXIsProcessTrusted() {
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
            if let pid = front?.processIdentifier {
                let appElem = AXUIElementCreateApplication(pid)
                var winObj: CFTypeRef?
                if AXUIElementCopyAttributeValue(
                    appElem,
                    kAXFocusedWindowAttribute as CFString,
                    &winObj
                ) == .success, let win = winObj {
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

    private static func lumaMAD(_ a: [UInt8], _ b: [UInt8]) -> Double {
        let n = min(a.count, b.count)
        guard n > 0 else { return 255.0 }
        var sum = 0
        for i in 0..<n {
            sum += abs(Int(a[i]) - Int(b[i]))
        }
        return Double(sum) / Double(n)
    }
}
