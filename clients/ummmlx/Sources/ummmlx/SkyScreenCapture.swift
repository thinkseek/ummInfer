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
    private var lastFrameDigest: UInt64 = 0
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
        maxWidth: Int = 1280,
        jpegQuality: CGFloat = 0.72,
        onFrame: @escaping @MainActor (SkyScreenFrame) -> Void,
        onError: @escaping @MainActor (String) -> Void
    ) {
        stop()
        frameSeq = 0
        lastFrameDigest = 0
        lastSentAt = .distantPast

        timerTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { break }
                do {
                    if let frame = try await self.captureSingleFrame(
                        maxWidth: maxWidth,
                        jpegQuality: jpegQuality,
                        skipIfUnchanged: true
                    ) {
                        onFrame(frame)
                    }
                } catch {
                    onError(error.localizedDescription)
                    // Back off slightly on transient capture errors.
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
        maxWidth: Int = 1280,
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

        let digest = Self.fastVisualDigest(cgImage)
        let now = Date()
        if skipIfUnchanged && digest == lastFrameDigest &&
            now.timeIntervalSince(lastSentAt) < 4.0 {
            return nil
        }

        let bitmap = NSBitmapImageRep(cgImage: cgImage)
        guard let jpeg = bitmap.representation(
            using: .jpeg,
            properties: [.compressionFactor: jpegQuality]
        ) else {
            throw SkyScreenCaptureError.encodeFailed
        }

        lastFrameDigest = digest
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
        let secureInput: Bool
    }

    private static func readSystemContext() -> SystemContext {
        let loc = CGEvent(source: nil)?.location ?? .zero
        let front = NSWorkspace.shared.frontmostApplication
        let appName = front?.localizedName ?? ""

        var focusedRole = ""
        var windowTitle = ""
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
            secureInput: secure
        )
    }

    /// Fast 64-bit FNV-1a visual stride hash to skip static unchanged frames.
    private static func fastVisualDigest(_ image: CGImage) -> UInt64 {
        guard let provider = image.dataProvider,
              let data = provider.data,
              let ptr = CFDataGetBytePtr(data) else {
            return 0
        }
        let len = CFDataGetLength(data)
        let stride = max(64, len / 1024)
        var h: UInt64 = 14695981039346656037
        var i = 0
        while i < len {
            h ^= UInt64(ptr[i])
            h &*= 1099511628211
            i += stride
        }
        return h
    }
}
