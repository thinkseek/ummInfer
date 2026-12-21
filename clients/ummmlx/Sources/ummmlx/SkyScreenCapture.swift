// SPDX-License-Identifier: Apache-2.0
// Native macOS ScreenCaptureKit continuous screen watcher + AX/SecureInput
// metadata collector for ummInfer Sky (PR #1 `visual_shared` live video feed).

import AppKit
import ApplicationServices
import Carbon.HIToolbox
import CoreGraphics
import Foundation
@preconcurrency import ScreenCaptureKit

/// Vision encoder grid capability negotiated from the ummInfer server
/// (`/v1/models` and `transcription_session.updated -> session.computer_use.vision_grid`).
/// Keeps clients 100% model-agnostic across DeepSeek-V4.1 (`cell=42, nl=true`),
/// Inkling-2-Mini (`cell=40, nl=false`), MiniCPM-o (`cell=28, nl=false`), and future VLMs.
struct SkyVisionGridSpec: Equatable, Sendable {
    let patchSize: Int
    let mergeSize: Int
    let cellPx: Int
    let maxImageTokens: Int
    let rowNewline: Bool
    let coordMode: String

    static let `default` = SkyVisionGridSpec(
        patchSize: 14,
        mergeSize: 3,
        cellPx: 42,
        maxImageTokens: 1024,
        rowNewline: true,
        coordMode: "image_pixels"
    )

    static func infer(modelName: String) -> SkyVisionGridSpec {
        let low = modelName.lowercased()
        if low.contains("inkling") || low.contains("tinker") {
            return SkyVisionGridSpec(
                patchSize: 20, mergeSize: 2, cellPx: 40,
                maxImageTokens: 1024, rowNewline: false, coordMode: "image_pixels"
            )
        }
        if low.contains("deepseek") || low.contains("dsv4") {
            return .default
        }
        return SkyVisionGridSpec(
            patchSize: 14, mergeSize: 2, cellPx: 28,
            maxImageTokens: 1024, rowNewline: false, coordMode: "image_pixels"
        )
    }

    static func parse(from dict: [String: Any]) -> SkyVisionGridSpec? {
        guard let cell = (dict["cell_px"] as? NSNumber)?.intValue, cell >= 8,
              let maxTok = (dict["max_image_tokens"] as? NSNumber)?.intValue, maxTok >= 64 else {
            return nil
        }
        let patch = (dict["patch_size"] as? NSNumber)?.intValue ?? max(1, cell / 2)
        let merge = (dict["merge_size"] as? NSNumber)?.intValue ?? max(1, cell / max(1, patch))
        let rowNewline = (dict["row_newline"] as? Bool) ?? false
        let coordMode = (dict["coord_mode"] as? String) ?? "image_pixels"
        return SkyVisionGridSpec(
            patchSize: patch,
            mergeSize: merge,
            cellPx: cell,
            maxImageTokens: maxTok,
            rowNewline: rowNewline,
            coordMode: coordMode
        )
    }

    func tokenCount(width: Int, height: Int) -> Int {
        let cell = max(1, cellPx)
        let nw = (max(1, width) + cell - 1) / cell
        let nh = (max(1, height) + cell - 1) / cell
        return rowNewline ? (nh * (nw + 1) + 2) : (nh * nw)
    }

    /// Universal adaptive capture-size solver matching C++ `plan_adaptive_vision_size`:
    /// - If `(logicalWidth, logicalHeight)` already fits inside `maxImageTokens`
    ///   (e.g. MacBook 1440x900, 1512x982), preserves exact 1:1 logical dimensions!
    /// - Otherwise solves the largest `cellPx`-aligned grid strictly within
    ///   `maxImageTokens` minimizing aspect-ratio distortion (zero gray border pad,
    ///   zero ViT/aligner edge zero-padding, exact 1:1 ViT 2D-RoPE correspondence).
    func planAdaptiveCaptureSize(logicalWidth: Int, logicalHeight: Int) -> (width: Int, height: Int) {
        guard logicalWidth > 0, logicalHeight > 0 else { return (1280, 720) }
        let cell = max(2, cellPx)
        let maxTok = max(64, maxImageTokens)
        if tokenCount(width: logicalWidth, height: logicalHeight) <= maxTok {
            return (max(2, logicalWidth & ~1), max(2, logicalHeight & ~1))
        }
        let aspect = Double(logicalWidth) / Double(logicalHeight)
        let nl = rowNewline ? 1 : 0
        let extra = rowNewline ? 2 : 0
        let minUtilTok = Int(floor(Double(maxTok) * 0.88))
        var bestNW = 1
        var bestNH = 1
        var bestDist = 1e9
        var bestToks = 0

        func consider(_ nw: Int, _ nh: Int, _ requireUtil: Bool) {
            guard nw >= 1, nh >= 1 else { return }
            let toks = nh * (nw + nl) + extra
            guard toks <= maxTok else { return }
            if requireUtil && toks < minUtilTok { return }
            let gridAspect = Double(nw) / Double(nh)
            let dist = abs(gridAspect - aspect) / aspect
            if dist + 1e-6 < bestDist || (abs(dist - bestDist) <= 1e-6 && toks > bestToks) {
                bestDist = dist
                bestToks = toks
                bestNW = nw
                bestNH = nh
            }
        }

        for pass in 0..<2 where bestToks == 0 {
            let reqUtil = (pass == 0)
            for nh in 1...maxTok {
                let maxNW = ((maxTok - extra) / nh) - nl
                if maxNW < 1 { break }
                let ideal = Int((aspect * Double(nh)).rounded())
                for d in -2...2 {
                    let nw = min(max(1, ideal + d), maxNW)
                    consider(nw, nh, reqUtil)
                }
                consider(maxNW, nh, reqUtil)
            }
        }
        return (bestNW * cell, bestNH * cell)
    }
}

/// Single strongly-typed coordinate frame unifying macOS Display Bounds
/// (global CoreGraphics top-left logical points, single or multi-monitor),
/// 1:1 VLM Image-Pixel Space (`captureWidth x captureHeight`), and Overlay UI.
struct SkyDisplayGeometry: Equatable, Sendable {
    let displayID: CGDirectDisplayID
    /// Global CoreGraphics top-left logical bounds of the captured display.
    let bounds: CGRect
    /// Exact 1:1 image-pixel dimensions delivered to the VLM.
    let captureWidth: Int
    let captureHeight: Int

    var logicalWidth: Int { max(1, Int(bounds.width.rounded())) }
    var logicalHeight: Int { max(1, Int(bounds.height.rounded())) }

    static func forDisplay(
        id: CGDirectDisplayID,
        spec: SkyVisionGridSpec = .default
    ) -> SkyDisplayGeometry {
        var b = CGDisplayBounds(id)
        if b.width < 1 || b.height < 1 {
            b = CGRect(x: 0, y: 0, width: 1440, height: 900)
        }
        let planned = spec.planAdaptiveCaptureSize(
            logicalWidth: Int(b.width.rounded()),
            logicalHeight: Int(b.height.rounded())
        )
        return SkyDisplayGeometry(
            displayID: id,
            bounds: b,
            captureWidth: planned.width,
            captureHeight: planned.height
        )
    }

    static func mainDisplay(spec: SkyVisionGridSpec = .default) -> SkyDisplayGeometry {
        forDisplay(id: CGMainDisplayID(), spec: spec)
    }

    /// Maps a global macOS CoreGraphics top-left point -> 1:1 VLM image pixel.
    func globalToModel(_ pt: CGPoint) -> CGPoint {
        let bw = max(1.0, Double(bounds.width))
        let bh = max(1.0, Double(bounds.height))
        let mx = (Double(pt.x) - Double(bounds.origin.x)) * Double(captureWidth) / bw
        let my = (Double(pt.y) - Double(bounds.origin.y)) * Double(captureHeight) / bh
        return CGPoint(x: mx, y: my)
    }

    /// Maps a global macOS CoreGraphics top-left rect -> 1:1 VLM image pixel rect.
    func globalToModel(_ rect: CGRect) -> CGRect {
        let bw = max(1.0, Double(bounds.width))
        let bh = max(1.0, Double(bounds.height))
        let sx = Double(captureWidth) / bw
        let sy = Double(captureHeight) / bh
        return CGRect(
            x: (Double(rect.origin.x) - Double(bounds.origin.x)) * sx,
            y: (Double(rect.origin.y) - Double(bounds.origin.y)) * sy,
            width: Double(rect.size.width) * sx,
            height: Double(rect.size.height) * sy
        )
    }

    /// Maps a 1:1 VLM image-pixel point (or normalized `(0..1]` fallback) ->
    /// exact global macOS CoreGraphics top-left logical point clamped to this display.
    func modelToGlobal(x: Double, y: Double) -> CGPoint {
        let cw = max(1.0, Double(captureWidth))
        let ch = max(1.0, Double(captureHeight))
        let bw = max(1.0, Double(bounds.width))
        let bh = max(1.0, Double(bounds.height))
        let localX: Double
        let localY: Double
        if x > 0.0 && x <= 1.0 && y > 0.0 && y <= 1.0 {
            localX = x * bw
            localY = y * bh
        } else {
            localX = x * bw / cw
            localY = y * bh / ch
        }
        let clampedX = min(max(0.0, localX), max(0.0, bw - 1.0))
        let clampedY = min(max(0.0, localY), max(0.0, bh - 1.0))
        return CGPoint(
            x: Double(bounds.origin.x) + clampedX,
            y: Double(bounds.origin.y) + clampedY
        )
    }

    /// Clamps a point strictly inside 1:1 VLM image space `[0..captureW-1, 0..captureH-1]`.
    func clampModelPoint(x: Double, y: Double) -> CGPoint {
        let cw = max(1.0, Double(captureWidth))
        let ch = max(1.0, Double(captureHeight))
        var rx = x
        var ry = y
        if rx > 0.0 && rx <= 1.0 && ry > 0.0 && ry <= 1.0 {
            rx *= cw
            ry *= ch
        }
        return CGPoint(
            x: min(max(0.0, rx), max(0.0, cw - 1.0)),
            y: min(max(0.0, ry), max(0.0, ch - 1.0))
        )
    }

    /// Maps a 1:1 VLM image-pixel size (e.g. annotate rect/radius) -> display logical size.
    func modelSizeToGlobal(width: Double, height: Double) -> CGSize {
        let sx = Double(bounds.width) / max(1.0, Double(captureWidth))
        let sy = Double(bounds.height) / max(1.0, Double(captureHeight))
        return CGSize(width: width * sx, height: height * sy)
    }

    /// Converts a global macOS CoreGraphics top-left point -> overlay window-local top-left point.
    func globalToOverlayLocal(_ pt: CGPoint) -> CGPoint {
        CGPoint(x: pt.x - bounds.origin.x, y: pt.y - bounds.origin.y)
    }

    /// Exact macOS multi-monitor CG (top-left of primary) -> AppKit (bottom-left of primary).
    static func globalCGToAppKit(_ pt: CGPoint, primaryScreenHeight: CGFloat) -> NSPoint {
        NSPoint(x: pt.x, y: primaryScreenHeight - pt.y)
    }
}

struct SkyAxElement: Equatable, Sendable {
    let id: Int
    let role: String
    let label: String
    let rect: CGRect

    var centerX: Int { Int((rect.origin.x + rect.size.width * 0.5).rounded()) }
    var centerY: Int { Int((rect.origin.y + rect.size.height * 0.5).rounded()) }
}

struct SkyScreenFrame: Sendable {
    let jpegData: Data
    let logicalWidth: Int
    let logicalHeight: Int
    let geometry: SkyDisplayGeometry
    let cursorX: Double
    let cursorY: Double
    let frontApp: String
    let windowTitle: String
    let focusedRole: String
    let axElements: String
    let axBoxes: [SkyAxElement]
    let secureInput: Bool
    let frameSeq: Int

    /// 1:1 VLM image-pixel coordinate space dimensions sent on the wire.
    var modelWidth: Int { geometry.captureWidth }
    var modelHeight: Int { geometry.captureHeight }

    init(
        jpegData: Data,
        logicalWidth: Int,
        logicalHeight: Int,
        geometry: SkyDisplayGeometry? = nil,
        cursorX: Double,
        cursorY: Double,
        frontApp: String,
        windowTitle: String,
        focusedRole: String,
        axElements: String,
        axBoxes: [SkyAxElement] = [],
        secureInput: Bool,
        frameSeq: Int
    ) {
        self.jpegData = jpegData
        self.logicalWidth = logicalWidth
        self.logicalHeight = logicalHeight
        self.geometry = geometry ?? SkyDisplayGeometry(
            displayID: CGMainDisplayID(),
            bounds: CGRect(x: 0, y: 0, width: logicalWidth, height: logicalHeight),
            captureWidth: logicalWidth,
            captureHeight: logicalHeight
        )
        self.cursorX = cursorX
        self.cursorY = cursorY
        self.frontApp = frontApp
        self.windowTitle = windowTitle
        self.focusedRole = focusedRole
        self.axElements = axElements
        self.axBoxes = axBoxes
        self.secureInput = secureInput
        self.frameSeq = frameSeq
    }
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

enum SkyPostActionSettleProfile: Equatable, Sendable {
    /// Continuous motion / typing / game keystrokes: ultra-fast 85 ms settle.
    case fast
    /// Clicks, hotkeys, and single key presses: 120 ms initial + 1x 160 ms retry if zero pixel change.
    case interactive
    /// UI overlay / tab / navigation transitions (`cmd+shift+5`, `cmd+t/w`, `type + return`):
    /// adaptive early-return poll up to ~590 ms + 80 ms settle once paint starts.
    case transition
    /// App or URL launch (`open_app`, `open_url`): adaptive poll up to ~840 ms.
    case launch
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
    private var lastRawCGImage: CGImage?
    private var lastRawCapturedAt: Date = .distantPast
    private var lastGeometry: SkyDisplayGeometry = SkyDisplayGeometry.mainDisplay(spec: .default)
    private var lastFrontApp: String = ""
    private var lastWindowTitle: String = ""
    private var lastSentAt: Date = .distantPast
    private static var enhancedAxPIDs: Set<pid_t> = []
    var visionGridSpec: SkyVisionGridSpec = .default

    var isRunning: Bool { timerTask != nil }

    static func hasScreenRecordingPermission() -> Bool {
        CGPreflightScreenCaptureAccess()
    }

    static func requestScreenRecordingPermission() -> Bool {
        CGRequestScreenCaptureAccess()
    }

    func start(
        intervalSeconds: Double = 1.0,
        maxWidth: Int? = nil,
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
        maxWidth: Int? = nil,
        jpegQuality: CGFloat = 0.78,
        skipIfUnchanged: Bool = false,
        ignoreCooldown: Bool = false,
        lastClickPoint: CGPoint? = nil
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

        // Deterministically bind to the primary display (matching CGMainDisplayID)
        // so capture, AX, overlay, and CGEvent never disagree on multi-monitor Macs.
        let mainID = CGMainDisplayID()
        guard let display = content.displays.first(where: { $0.displayID == mainID })
                ?? content.displays.first else {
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

        var geometry = SkyDisplayGeometry.forDisplay(
            id: display.displayID,
            spec: visionGridSpec
        )
        if let explicitMaxW = maxWidth, explicitMaxW > 0, geometry.logicalWidth > explicitMaxW {
            let scale = Double(explicitMaxW) / Double(geometry.logicalWidth)
            let ow = max(320, Int((Double(geometry.logicalWidth) * scale).rounded()) & ~1)
            let oh = max(180, Int((Double(geometry.logicalHeight) * scale).rounded()) & ~1)
            geometry = SkyDisplayGeometry(
                displayID: geometry.displayID,
                bounds: geometry.bounds,
                captureWidth: ow,
                captureHeight: oh
            )
        }
        let logicalW = geometry.logicalWidth
        let logicalH = geometry.logicalHeight
        let outW = geometry.captureWidth
        let outH = geometry.captureHeight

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
        let meta = Self.readSystemContext(geometry: geometry)
        let now = Date()
        if skipIfUnchanged && !lastLumaGrid.isEmpty && lastLumaGrid.count == luma.count {
            let diff = Self.lumaChangeStats(lastLumaGrid, luma)
            let contextChanged =
                meta.frontApp != lastFrontApp ||
                meta.windowTitle != lastWindowTitle
            let minCooldown: TimeInterval = ignoreCooldown ? 0.0 : (contextChanged ? 0.35 : 0.85)
            if minCooldown > 0.0 && now.timeIntervalSince(lastSentAt) < minCooldown {
                return nil
            }
            // Ignore single-tile cursor blinks / spinners / clock ticks (1-2 tiles);
            // emit immediately on app/window switch, broad visual change, or >= 3
            // changed tiles (dialog, canvas stroke, form edit, page navigation).
            if !contextChanged && diff.globalMAD < 2.2 &&
                !(diff.changedTiles >= 3 && diff.maxTileMAD >= 9.0) {
                return nil
            }
        }

        // Stamp 1:1 image-pixel grounding HUD onto the VLM JPEG copy ONLY (never
        // shown on the user's real display): 200px interior cyan coordinate grid +
        // Set-of-Mark `[1]..[N]` badges + optional magenta `LAST(x,y)` crosshair,
        // all strictly in the exact 1:1 `captureWidth x captureHeight` frame!
        let vlmImage = Self.overlayGroundingHUD(
            cgImage,
            logicalWidth: outW,
            logicalHeight: outH,
            axBoxes: meta.axBoxes,
            lastClickPoint: lastClickPoint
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
        lastRawCGImage = cgImage
        lastRawCapturedAt = now
        lastGeometry = geometry
        lastFrontApp = meta.frontApp
        lastWindowTitle = meta.windowTitle
        lastSentAt = now
        frameSeq += 1

        return SkyScreenFrame(
            jpegData: jpeg,
            logicalWidth: logicalW,
            logicalHeight: logicalH,
            geometry: geometry,
            cursorX: meta.cursorX,
            cursorY: meta.cursorY,
            frontApp: meta.frontApp,
            windowTitle: meta.windowTitle,
            focusedRole: meta.focusedRole,
            axElements: meta.axElements,
            axBoxes: meta.axBoxes,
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

    /// Adaptive fast post-action capture: classifies actions into `.fast`
    /// (85 ms for drag/scroll/game keys), `.interactive` (120 ms + 1x 160 ms
    /// re-check if zero pixel change), `.transition` (early-exit poll up to
    /// ~590 ms for `cmd+shift+5`, tab switches, or URL submit), and `.launch`
    /// (`open_app`/`open_url` up to ~840 ms) so UI transitions NEVER send back
    /// half-rendered or pre-action screenshots!
    func captureSettledFrameAfterAction(
        launchedAppOrURL: Bool,
        settleProfile: SkyPostActionSettleProfile? = nil,
        baseline: SkyActionBaseline? = nil,
        lastClickPoint: CGPoint? = nil,
        maxWidth: Int? = nil,
        jpegQuality: CGFloat = 0.78
    ) async -> (frame: SkyScreenFrame?, diff: SkyActionVisualDiff?) {
        guard Self.hasScreenRecordingPermission() else { return (nil, nil) }
        let profile: SkyPostActionSettleProfile = settleProfile ?? (launchedAppOrURL ? .launch : .interactive)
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

        switch profile {
        case .fast:
            try? await Task.sleep(nanoseconds: 85_000_000)
            let frame = try? await captureSingleFrame(
                maxWidth: maxWidth,
                jpegQuality: jpegQuality,
                skipIfUnchanged: false,
                lastClickPoint: lastClickPoint
            )
            return wrap(frame)

        case .interactive:
            try? await Task.sleep(nanoseconds: 120_000_000)
            let first = try? await captureSingleFrame(
                maxWidth: maxWidth,
                jpegQuality: jpegQuality,
                skipIfUnchanged: false,
                lastClickPoint: lastClickPoint
            )
            let wrapped = wrap(first)
            if let d = wrapped.1, d.screenChanged {
                return wrapped
            }
            // No visible pixel change yet after 120 ms (e.g. macOS menu, dialog,
            // or web button transition still animating) -> wait 160 ms and re-check once!
            try? await Task.sleep(nanoseconds: 160_000_000)
            let retry = (try? await captureSingleFrame(
                maxWidth: maxWidth,
                jpegQuality: jpegQuality,
                skipIfUnchanged: false,
                lastClickPoint: lastClickPoint
            )) ?? first
            return wrap(retry)

        case .transition:
            // Poll up to 4 times (~590 ms max) for `cmd+shift+5`, tab open/close,
            // or `type + return` navigation; return early as soon as UI paints!
            var latestFrame: SkyScreenFrame?
            for attempt in 0..<4 {
                try? await Task.sleep(nanoseconds: attempt == 0 ? 200_000_000 : 130_000_000)
                guard let frame = try? await captureSingleFrame(
                    maxWidth: maxWidth,
                    jpegQuality: jpegQuality,
                    skipIfUnchanged: false,
                    lastClickPoint: lastClickPoint
                ) else {
                    continue
                }
                latestFrame = frame
                let ctxChanged = frame.frontApp != baseApp || frame.windowTitle != baseTitle
                let pxChanged: Bool
                if !baseCoarse.isEmpty && baseCoarse.count == lastLumaGrid.count {
                    let d = Self.lumaChangeStats(baseCoarse, lastLumaGrid)
                    pxChanged = d.globalMAD >= 1.6 || (d.changedTiles >= 2 && d.maxTileMAD >= 8.0)
                } else {
                    pxChanged = true
                }
                if ctxChanged || pxChanged {
                    try? await Task.sleep(nanoseconds: 85_000_000)
                    let settled = (try? await captureSingleFrame(
                        maxWidth: maxWidth,
                        jpegQuality: jpegQuality,
                        skipIfUnchanged: false,
                        lastClickPoint: lastClickPoint
                    )) ?? frame
                    return wrap(settled)
                }
            }
            return wrap(latestFrame)

        case .launch:
            // Poll up to 7 times (~840 ms max), returning immediately once the new
            // window/page visibly renders!
            for attempt in 0..<7 {
                try? await Task.sleep(nanoseconds: attempt == 0 ? 180_000_000 : 110_000_000)
                guard let frame = try? await captureSingleFrame(
                    maxWidth: maxWidth,
                    jpegQuality: jpegQuality,
                    skipIfUnchanged: false,
                    lastClickPoint: lastClickPoint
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
                        skipIfUnchanged: false,
                        lastClickPoint: lastClickPoint
                    )) ?? frame
                    return wrap(settled)
                }
            }
            let finalFrame = try? await captureSingleFrame(
                maxWidth: maxWidth,
                jpegQuality: jpegQuality,
                skipIfUnchanged: false,
                lastClickPoint: lastClickPoint
            )
            return wrap(finalFrame)
        }
    }

    /// Backward-compatible wrapper stamping the coordinate grid & ruler without SoM boxes.
    nonisolated static func overlayCoordinateRuler(
        _ image: CGImage,
        logicalWidth: Int,
        logicalHeight: Int
    ) -> CGImage? {
        overlayGroundingHUD(
            image,
            logicalWidth: logicalWidth,
            logicalHeight: logicalHeight,
            axBoxes: [],
            lastClickPoint: nil
        )
    }

    /// Renders a high-precision visual grounding HUD onto the VLM JPEG copy ONLY
    /// (never shown on the user's real display):
    /// 1. Faint 200px interior cyan dashed coordinate grid + 400x200 `(x,y)`
    ///    intersection anchors + top/left 200px logical coordinate rulers.
    /// 2. Set-of-Mark (`[1]..[N]`) numbered badges + amber hitboxes for extracted
    ///    webpage (`AXWebArea`) / native UI controls, with automatic above/below
    ///    alternation so tight horizontal toolbars never have overlapping numbers.
    /// 3. Bright magenta `LAST(x,y)` visual-servoing crosshair showing where the
    ///    most recent click actually landed so Sky can self-correct instantly.
    nonisolated static func overlayGroundingHUD(
        _ image: CGImage,
        logicalWidth: Int,
        logicalHeight: Int,
        axBoxes: [SkyAxElement] = [],
        lastClickPoint: CGPoint? = nil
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
        let gridStepX = 200
        let gridStepY = 200

        let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = nsCtx

        // 1. Faint interior 200px dashed cyan coordinate grid so canvas / unlabeled
        //    regions always have an anchor within <= 100 logical px!
        ctx.saveGState()
        ctx.setStrokeColor(CGColor(red: 0.15, green: 0.82, blue: 1.0, alpha: 0.22))
        ctx.setLineWidth(0.75)
        ctx.setLineDash(phase: 0, lengths: [4.0, 4.0])
        var gx = gridStepX
        while gx < logicalWidth - 20 {
            let px = CGFloat(gx) * scaleX
            ctx.move(to: CGPoint(x: px, y: 0))
            ctx.addLine(to: CGPoint(x: px, y: CGFloat(h)))
            gx += gridStepX
        }
        var gy = gridStepY
        while gy < logicalHeight - 20 {
            let py = CGFloat(h) - CGFloat(gy) * scaleY
            ctx.move(to: CGPoint(x: 0, y: py))
            ctx.addLine(to: CGPoint(x: CGFloat(w), y: py))
            gy += gridStepY
        }
        ctx.strokePath()
        ctx.restoreGState()

        // Interior `(x,y)` intersection pills every 400x200 px (subtle, compact).
        let gridAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 9.5, weight: .semibold),
            .foregroundColor: NSColor(calibratedRed: 0.72, green: 0.96, blue: 1.0, alpha: 0.84),
        ]
        var ix = 400
        while ix < logicalWidth - 80 {
            var iy = 200
            while iy < logicalHeight - 60 {
                let px = CGFloat(ix) * scaleX
                let py = CGFloat(h) - CGFloat(iy) * scaleY
                let text = NSString(string: "\(ix),\(iy)")
                let tsz = text.size(withAttributes: gridAttrs)
                let pillRect = CGRect(x: px + 2, y: py - tsz.height - 1, width: tsz.width + 4, height: tsz.height + 1)
                ctx.setFillColor(CGColor(red: 0.04, green: 0.08, blue: 0.14, alpha: 0.44))
                ctx.fill(pillRect)
                text.draw(at: NSPoint(x: pillRect.minX + 2, y: pillRect.minY + 0.5), withAttributes: gridAttrs)
                iy += 200
            }
            ix += 400
        }

        // Top X-axis & Left Y-axis crisp ruler ticks every 200 image px.
        let rulerAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 10.5, weight: .bold),
            .foregroundColor: NSColor(calibratedWhite: 1.0, alpha: 0.95),
        ]
        var xVal = gridStepX
        while xVal < logicalWidth - 30 {
            let px = CGFloat(xVal) * scaleX
            let label = NSString(string: "\(xVal)")
            let lsz = label.size(withAttributes: rulerAttrs)
            let boxW = lsz.width + 5
            let boxH = lsz.height + 2
            ctx.setFillColor(CGColor(red: 0.05, green: 0.09, blue: 0.16, alpha: 0.76))
            ctx.fill(CGRect(x: px - boxW * 0.5, y: CGFloat(h) - boxH - 1, width: boxW, height: boxH))
            ctx.setStrokeColor(CGColor(red: 0.30, green: 0.88, blue: 1.0, alpha: 0.84))
            ctx.setLineWidth(1.0)
            ctx.move(to: CGPoint(x: px, y: CGFloat(h)))
            ctx.addLine(to: CGPoint(x: px, y: CGFloat(h) - boxH - 3))
            ctx.strokePath()
            label.draw(at: NSPoint(x: px - lsz.width * 0.5, y: CGFloat(h) - boxH), withAttributes: rulerAttrs)
            xVal += gridStepX
        }
        var yVal = gridStepY
        while yVal < logicalHeight - 25 {
            let py = CGFloat(h) - CGFloat(yVal) * scaleY
            let label = NSString(string: "\(yVal)")
            let lsz = label.size(withAttributes: rulerAttrs)
            let boxH = lsz.height + 2
            ctx.setFillColor(CGColor(red: 0.05, green: 0.09, blue: 0.16, alpha: 0.76))
            ctx.fill(CGRect(x: 1, y: py - boxH * 0.5, width: lsz.width + 6, height: boxH))
            ctx.setStrokeColor(CGColor(red: 0.30, green: 0.88, blue: 1.0, alpha: 0.84))
            ctx.setLineWidth(1.0)
            ctx.move(to: CGPoint(x: 0, y: py))
            ctx.addLine(to: CGPoint(x: 8, y: py))
            ctx.strokePath()
            label.draw(at: NSPoint(x: 3.5, y: py - lsz.height * 0.5), withAttributes: rulerAttrs)
            yVal += gridStepY
        }

        // 2. Set-of-Mark (`1..N`) numbered hitboxes for extracted web/native controls.
        if !axBoxes.isEmpty {
            let badgeAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedSystemFont(ofSize: 10.5, weight: .heavy),
                .foregroundColor: NSColor.white,
            ]
            var placedBadges: [CGRect] = []
            for box in axBoxes {
                let bx = box.rect.origin.x * scaleX
                let bw = max(6.0, box.rect.size.width * scaleX)
                let bh = max(6.0, box.rect.size.height * scaleY)
                // Logical top-left -> CGContext bottom-left Y.
                let byBottom = CGFloat(h) - (box.rect.origin.y + box.rect.size.height) * scaleY
                let cgRect = CGRect(x: bx, y: byBottom, width: bw, height: bh)

                ctx.setStrokeColor(CGColor(red: 1.0, green: 0.72, blue: 0.05, alpha: 0.80))
                ctx.setLineWidth(1.1)
                ctx.stroke(cgRect)

                let numStr = NSString(string: "\(box.id)")
                let nsz = numStr.size(withAttributes: badgeAttrs)
                let padW = max(13.0, nsz.width + 5.0)
                let padH = nsz.height + 1.5
                let midX = bx + bw * 0.5 - padW * 0.5

                // Candidate badge positions: above-center, below-center, top-left,
                // bottom-right — pick the first non-overlapping spot inside canvas so
                // dense toolbars (like Excalidraw's 42px icon strip) stay 100% crisp!
                let candidates: [CGRect] = [
                    CGRect(x: midX, y: cgRect.maxY + 1.5, width: padW, height: padH),
                    CGRect(x: midX, y: cgRect.minY - padH - 1.5, width: padW, height: padH),
                    CGRect(x: bx - 1.0, y: cgRect.maxY - padH + 2.0, width: padW, height: padH),
                    CGRect(x: cgRect.maxX - padW + 1.0, y: cgRect.minY - 2.0, width: padW, height: padH),
                ]
                var chosen = candidates[0]
                for cand in candidates {
                    let clamped = CGRect(
                        x: max(1.0, min(CGFloat(w) - cand.width - 1.0, cand.minX)),
                        y: max(1.0, min(CGFloat(h) - cand.height - 1.0, cand.minY)),
                        width: cand.width,
                        height: cand.height
                    )
                    if !placedBadges.contains(where: { $0.intersects(clamped.insetBy(dx: -1.0, dy: -1.0)) }) {
                        chosen = clamped
                        break
                    }
                    chosen = clamped
                }
                placedBadges.append(chosen)

                ctx.setFillColor(CGColor(red: 0.88, green: 0.16, blue: 0.14, alpha: 0.94))
                ctx.fill(chosen)
                ctx.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.92))
                ctx.setLineWidth(0.85)
                ctx.stroke(chosen)
                numStr.draw(
                    at: NSPoint(x: chosen.minX + (chosen.width - nsz.width) * 0.5, y: chosen.minY + 0.5),
                    withAttributes: badgeAttrs
                )
            }
        }

        // 3. Visual-servoing last-click crosshair (`LAST(x,y)`) on post-action frames.
        if let clickPt = lastClickPoint,
           clickPt.x >= 0, clickPt.y >= 0,
           clickPt.x <= Double(logicalWidth), clickPt.y <= Double(logicalHeight) {
            let cx = CGFloat(clickPt.x) * scaleX
            let cy = CGFloat(h) - CGFloat(clickPt.y) * scaleY
            let r: CGFloat = 10.0
            let arm: CGFloat = 16.0
            ctx.saveGState()
            ctx.setStrokeColor(CGColor(red: 1.0, green: 0.05, blue: 0.90, alpha: 0.95))
            ctx.setLineWidth(2.0)
            ctx.strokeEllipse(in: CGRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2))
            ctx.move(to: CGPoint(x: cx - arm, y: cy))
            ctx.addLine(to: CGPoint(x: cx + arm, y: cy))
            ctx.move(to: CGPoint(x: cx, y: cy - arm))
            ctx.addLine(to: CGPoint(x: cx, y: cy + arm))
            ctx.strokePath()
            let tag = NSString(string: "LAST(\(Int(clickPt.x.rounded())),\(Int(clickPt.y.rounded())))")
            let tagAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedSystemFont(ofSize: 8.5, weight: .bold),
                .foregroundColor: NSColor.white,
            ]
            let tsz = tag.size(withAttributes: tagAttrs)
            let tx = max(2.0, min(CGFloat(w) - tsz.width - 8.0, cx + 13.0))
            let ty = max(2.0, min(CGFloat(h) - tsz.height - 4.0, cy - tsz.height * 0.5))
            let tagRect = CGRect(x: tx, y: ty, width: tsz.width + 6.0, height: tsz.height + 2.0)
            ctx.setFillColor(CGColor(red: 0.78, green: 0.04, blue: 0.68, alpha: 0.90))
            ctx.fill(tagRect)
            tag.draw(at: NSPoint(x: tagRect.minX + 3.0, y: tagRect.minY + 1.0), withAttributes: tagAttrs)
            ctx.restoreGState()
        }

        NSGraphicsContext.restoreGraphicsState()
        return ctx.makeImage()
    }

    /// Async fresh-guaranteed vernier loupe crop for `zoom_region(x, y, radius)`:
    /// refreshes the underlying full-screen capture if older than 0.5 s so
    /// `zoom_region` NEVER crops an outdated frame!
    func captureFreshZoomRegionFrame(
        cx: Double,
        cy: Double,
        radius: Double = 84.0,
        jpegQuality: CGFloat = 0.84
    ) async -> (frame: SkyScreenFrame, summary: String)? {
        if lastRawCGImage == nil || Date().timeIntervalSince(lastRawCapturedAt) > 0.5 {
            if Self.hasScreenRecordingPermission() {
                _ = try? await captureSingleFrame(skipIfUnchanged: false)
            }
        }
        return captureZoomRegionFrame(cx: cx, cy: cy, radius: radius, jpegQuality: jpegQuality)
    }

    /// Coarse-to-fine sub-1px vernier loupe crop for `zoom_region(x, y, radius)`.
    /// Crops straight from the cached native screenshot (zero OS latency), scales
    /// with nearest-neighbor magnification (8x..24x), and draws exact full-screen
    /// 1px/5px/10px vernier rulers + hollow coarse reticle.
    func captureZoomRegionFrame(
        cx: Double,
        cy: Double,
        radius: Double = 84.0,
        jpegQuality: CGFloat = 0.84
    ) -> (frame: SkyScreenFrame, summary: String)? {
        guard let src = lastRawCGImage else { return nil }
        let fullW = src.width
        let fullH = src.height
        guard fullW >= 320, fullH >= 180 else { return nil }
        let outW = 1344
        let outH = 840
        let r = min(260.0, max(18.0, radius))
        let halfW = max(18, Int(r.rounded()))
        let halfH = max(12, Int((r * Double(outH) / Double(outW)).rounded()))
        let cw = min(fullW, halfW * 2)
        let ch = min(fullH, halfH * 2)
        let x0 = max(0, min(fullW - cw, Int(cx.rounded()) - cw / 2))
        let y0 = max(0, min(fullH - ch, Int(cy.rounded()) - ch / 2))
        let x1 = x0 + cw
        let y1 = y0 + ch
        guard let cropped = src.cropping(to: CGRect(x: x0, y: y0, width: cw, height: ch)) else {
            return nil
        }

        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil, width: outW, height: outH, bitsPerComponent: 8,
            bytesPerRow: outW * 4, space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .none
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: outW, height: outH))

        let sx = CGFloat(outW) / CGFloat(cw)
        let sy = CGFloat(outH) / CGFloat(ch)
        let mag = ((Double(sx) + Double(sy)) * 0.5 * 10.0).rounded() / 10.0
        func tx(_ px: Double) -> CGFloat { (CGFloat(px) - CGFloat(x0) + 0.5) * sx }
        func ty(_ py: Double) -> CGFloat { CGFloat(outH) - (CGFloat(py) - CGFloat(y0) + 0.5) * sy }

        let majorStep = cw <= 70 ? 5 : (cw <= 190 ? 10 : 20)
        let minorStep = cw <= 70 ? 1 : (cw <= 190 ? 5 : 10)
        let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = nsCtx

        // Minor hairlines
        ctx.setStrokeColor(CGColor(red: 0.0, green: 0.82, blue: 1.0, alpha: minorStep == 1 ? 0.16 : 0.28))
        ctx.setLineWidth(1.0)
        var gx = ((x0 + minorStep - 1) / minorStep) * minorStep
        while gx < x1 {
            if gx % majorStep != 0 {
                let ix = tx(Double(gx))
                ctx.move(to: CGPoint(x: ix, y: 0)); ctx.addLine(to: CGPoint(x: ix, y: CGFloat(outH)))
            }
            gx += minorStep
        }
        var gy = ((y0 + minorStep - 1) / minorStep) * minorStep
        while gy < y1 {
            if gy % majorStep != 0 {
                let iy = ty(Double(gy))
                ctx.move(to: CGPoint(x: 0, y: iy)); ctx.addLine(to: CGPoint(x: CGFloat(outW), y: iy))
            }
            gy += minorStep
        }
        ctx.strokePath()

        // Major labeled full-screen lines + edge pills
        let lblAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .bold),
            .foregroundColor: NSColor(calibratedRed: 0.98, green: 0.94, blue: 0.50, alpha: 1.0),
        ]
        ctx.setStrokeColor(CGColor(red: 0.22, green: 0.74, blue: 0.97, alpha: 0.56))
        ctx.setLineWidth(1.0)
        gx = ((x0 + majorStep - 1) / majorStep) * majorStep
        while gx < x1 {
            let ix = tx(Double(gx))
            ctx.move(to: CGPoint(x: ix, y: 0)); ctx.addLine(to: CGPoint(x: ix, y: CGFloat(outH)))
            ctx.strokePath()
            let s = NSString(string: "\(gx)")
            let sz = s.size(withAttributes: lblAttrs)
            let bx = max(2, min(CGFloat(outW) - sz.width - 10, ix - sz.width * 0.5 - 4))
            ctx.setFillColor(CGColor(red: 0.04, green: 0.07, blue: 0.13, alpha: 0.86))
            ctx.fill(CGRect(x: bx, y: CGFloat(outH) - sz.height - 16, width: sz.width + 8, height: sz.height + 3))
            s.draw(at: NSPoint(x: bx + 4, y: CGFloat(outH) - sz.height - 15), withAttributes: lblAttrs)
            gx += majorStep
        }
        gy = ((y0 + majorStep - 1) / majorStep) * majorStep
        while gy < y1 {
            let iy = ty(Double(gy))
            ctx.move(to: CGPoint(x: 0, y: iy)); ctx.addLine(to: CGPoint(x: CGFloat(outW), y: iy))
            ctx.strokePath()
            let s = NSString(string: "\(gy)")
            let sz = s.size(withAttributes: lblAttrs)
            let by = max(28, min(CGFloat(outH) - 44, iy - sz.height * 0.5))
            ctx.setFillColor(CGColor(red: 0.04, green: 0.07, blue: 0.13, alpha: 0.86))
            ctx.fill(CGRect(x: 14, y: by - 1, width: sz.width + 8, height: sz.height + 3))
            s.draw(at: NSPoint(x: 18, y: by), withAttributes: lblAttrs)
            gy += majorStep
        }

        // Hollow coarse crosshair
        let icx = tx(cx), icy = ty(cy)
        let gap = max(10.0, sx * 1.4), arm = max(24.0, sx * 4.5)
        ctx.setStrokeColor(CGColor(red: 0.96, green: 0.25, blue: 0.37, alpha: 0.92))
        ctx.setLineWidth(2.0)
        ctx.strokeEllipse(in: CGRect(x: icx - gap, y: icy - gap, width: gap * 2, height: gap * 2))
        ctx.move(to: CGPoint(x: icx - arm, y: icy)); ctx.addLine(to: CGPoint(x: icx - gap, y: icy))
        ctx.move(to: CGPoint(x: icx + gap, y: icy)); ctx.addLine(to: CGPoint(x: icx + arm, y: icy))
        ctx.move(to: CGPoint(x: icx, y: icy - arm)); ctx.addLine(to: CGPoint(x: icx, y: icy - gap))
        ctx.move(to: CGPoint(x: icx, y: icy + gap)); ctx.addLine(to: CGPoint(x: icx, y: icy + arm))
        ctx.strokePath()
        NSGraphicsContext.restoreGraphicsState()

        guard let outImg = ctx.makeImage(),
              let jpeg = NSBitmapImageRep(cgImage: outImg).representation(
                using: .jpeg, properties: [.compressionFactor: jpegQuality]
              ) else { return nil }
        frameSeq += 1
        let frame = SkyScreenFrame(
            jpegData: jpeg,
            logicalWidth: lastGeometry.logicalWidth,
            logicalHeight: lastGeometry.logicalHeight,
            geometry: lastGeometry,
            cursorX: cx, cursorY: cy,
            frontApp: lastFrontApp,
            windowTitle: lastWindowTitle,
            focusedRole: "",
            axElements: "",
            axBoxes: [],
            secureInput: false,
            frameSeq: frameSeq
        )
        let summary = "ZOOM \(mag)x crop of FULL-SCREEN X=[\(x0)..\(x1 - 1)], Y=[\(y0)..\(y1 - 1)] (coarse=(\(Int(cx.rounded())),\(Int(cy.rounded())))). Major lines every \(majorStep)px, minor every \(minorStep)px. Read exact full-screen (x,y) off ticks and act!"
        return (frame, summary)
    }

    private struct SystemContext {
        let cursorX: Double
        let cursorY: Double
        let frontApp: String
        let windowTitle: String
        let focusedRole: String
        let axElements: String
        let axBoxes: [SkyAxElement]
        let secureInput: Bool
    }

    private static let interactiveAxRoles: Set<String> = [
        "AXButton", "AXTextField", "AXTextArea", "AXLink",
        "AXTab", "AXCheckBox", "AXPopUpButton", "AXMenuItem",
        "AXRadioButton", "AXSearchField", "AXComboBox", "AXMenuButton",
        "AXSlider"
    ]

    nonisolated static func shortAxRole(_ role: String) -> String {
        switch role {
        case "AXButton": return "Btn"
        case "AXCheckBox": return "Chk"
        case "AXRadioButton": return "Rad"
        case "AXPopUpButton", "AXMenuButton": return "Pop"
        case "AXTextField", "AXSearchField", "AXTextArea", "AXComboBox": return "Txt"
        case "AXLink": return "Link"
        case "AXTab": return "Tab"
        case "AXMenuItem": return "Menu"
        case "AXSlider": return "Sld"
        default:
            return role.hasPrefix("AX") ? String(role.dropFirst(2)) : role
        }
    }

    /// Formats numbered Set-of-Mark AX boxes cleanly within `maxBytes` UTF-8 bytes
    /// (whole-entry boundary truncation — never cuts mid-entry or mid-UTF-8!).
    nonisolated static func formatAxElements(
        _ boxes: [SkyAxElement],
        maxBytes: Int = 900
    ) -> String {
        var parts: [String] = []
        var usedBytes = 0
        for b in boxes {
            let entry: String
            if !b.label.isEmpty {
                entry = "[\(b.id)] \(b.role) \"\(b.label)\" (\(b.centerX),\(b.centerY))"
            } else {
                entry = "[\(b.id)] \(b.role) (\(b.centerX),\(b.centerY))"
            }
            let sep = parts.isEmpty ? 0 : 2
            let need = sep + entry.utf8.count
            if usedBytes + need > maxBytes {
                break
            }
            parts.append(entry)
            usedBytes += need
        }
        return parts.joined(separator: "; ")
    }

    private static func readAxFrame(_ elem: AXUIElement) -> CGRect? {
        var posRef: CFTypeRef?
        var sizeRef: CFTypeRef?
        var pos = CGPoint.zero
        var sz = CGSize.zero
        guard AXUIElementCopyAttributeValue(elem, kAXPositionAttribute as CFString, &posRef) == .success,
              let pVal = posRef,
              AXValueGetValue(pVal as! AXValue, .cgPoint, &pos),
              AXUIElementCopyAttributeValue(elem, kAXSizeAttribute as CFString, &sizeRef) == .success,
              let sVal = sizeRef,
              AXValueGetValue(sVal as! AXValue, .cgSize, &sz) else {
            return nil
        }
        return CGRect(origin: pos, size: sz)
    }

    private static func readAxLabel(_ elem: AXUIElement, role: String) -> String {
        let attrs: [String] = [
            kAXTitleAttribute,
            kAXDescriptionAttribute,
            kAXHelpAttribute,
            kAXPlaceholderValueAttribute,
        ]
        for attr in attrs {
            var ref: CFTypeRef?
            if AXUIElementCopyAttributeValue(elem, attr as CFString, &ref) == .success,
               let s = ref as? String {
                let clean = s.trimmingCharacters(in: .whitespacesAndNewlines)
                if !clean.isEmpty {
                    return String(clean.prefix(20))
                        .replacingOccurrences(of: "\"", with: "'")
                        .replacingOccurrences(of: "\n", with: " ")
                        .replacingOccurrences(of: "\r", with: " ")
                }
            }
        }
        if role == "AXButton" || role == "AXPopUpButton" || role == "AXCheckBox" {
            var valRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(elem, kAXValueAttribute as CFString, &valRef) == .success,
               let s = valRef as? String {
                let clean = s.trimmingCharacters(in: .whitespacesAndNewlines)
                if !clean.isEmpty && clean.count <= 20 {
                    return clean.replacingOccurrences(of: "\"", with: "'")
                        .replacingOccurrences(of: "\n", with: " ")
                }
            }
        }
        return ""
    }

    /// Web-Content-First Accessibility extractor (< 6 ms):
    /// 1. Locates the primary `AXWebArea` inside browser/Electron windows FIRST
    ///    (BFS depth <= 16) so Chrome's Bookmarks Bar NEVER starves webpage buttons!
    /// 2. Extracts up to `maxItems` visible interactive DOM/native controls with
    ///    exact logical screen bounding boxes, sorted in clean reading order and
    ///    assigned 1-based Set-of-Mark IDs `[1]..[N]`.
    private static func collectVisibleAxElements(
        window: AXUIElement,
        geometry: SkyDisplayGeometry,
        maxItems: Int = 28
    ) -> [SkyAxElement] {
        let bounds = geometry.bounds
        // Phase A: Find the largest visible AXWebArea (and optional browser URL bar).
        var searchQueue: [(AXUIElement, Int)] = [(window, 0)]
        var sqIdx = 0
        var bestWebArea: AXUIElement?
        var bestWebAreaSize: CGFloat = 0
        var addressBarCandidate: (role: String, label: String, rect: CGRect)?

        while sqIdx < searchQueue.count && sqIdx < 480 {
            let (elem, depth) = searchQueue[sqIdx]
            sqIdx += 1

            var roleRef: CFTypeRef?
            let role = (AXUIElementCopyAttributeValue(elem, kAXRoleAttribute as CFString, &roleRef) == .success)
                ? (roleRef as? String ?? "")
                : ""

            if role == "AXWebArea" {
                if let rect = readAxFrame(elem), rect.width >= 200, rect.height >= 150 {
                    let area = rect.width * rect.height
                    if area > bestWebAreaSize {
                        bestWebAreaSize = area
                        bestWebArea = elem
                    }
                }
                continue
            }

            if addressBarCandidate == nil && (role == "AXTextField" || role == "AXComboBox"),
               let rect = readAxFrame(elem),
               rect.width >= 200, rect.height >= 16, rect.height <= 48,
               rect.midX >= bounds.minX, rect.midX <= bounds.maxX,
               rect.midY >= bounds.minY + 24, rect.midY <= bounds.minY + 130 {
                let lbl = readAxLabel(elem, role: role)
                if lbl.localizedCaseInsensitiveContains("address") ||
                    lbl.localizedCaseInsensitiveContains("search") ||
                    lbl.contains("地址") || lbl.contains("搜索") || rect.width >= 360 {
                    addressBarCandidate = ("Txt", lbl.isEmpty ? "AddressBar" : lbl, geometry.globalToModel(rect))
                }
            }

            if depth < 16 {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(elem, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement] {
                    for child in children.prefix(44) {
                        if searchQueue.count >= 900 { break }
                        searchQueue.append((child, depth + 1))
                    }
                }
            }
        }

        // Phase B: Extract interactive controls from AXWebArea (browsers/Electron)
        // or from the window root (native macOS apps like Finder/Notes/TextEdit).
        // Modern React/SPA web apps routinely nest interactive controls 16-30
        // AXGroup divs deep inside AXWebArea (~14 ms for 900 nodes).
        let startRoot = bestWebArea ?? window
        let maxDepth = bestWebArea != nil ? 32 : 16
        let maxVisited = bestWebArea != nil ? 900 : 500
        let reserveAddressSlot = (bestWebArea != nil && addressBarCandidate != nil) ? 1 : 0
        let targetLimit = max(1, maxItems - reserveAddressSlot)

        var queue: [(AXUIElement, Int)] = [(startRoot, 0)]
        var qIdx = 0
        var visited = 0
        var rawItems: [(role: String, label: String, rect: CGRect)] = []
        var seenKeys = Set<String>()

        while qIdx < queue.count && rawItems.count < targetLimit && visited < maxVisited {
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

            if interactiveAxRoles.contains(role),
               let rect = readAxFrame(elem),
               rect.width >= 8, rect.height >= 8,
               rect.width <= bounds.width * 0.92,
               rect.height <= bounds.height * 0.85 {
                let localMidX = rect.midX - bounds.minX
                let localMidY = rect.midY - bounds.minY
                let inBounds = localMidX >= 4 && localMidX < bounds.width - 4 &&
                    localMidY >= 4 && localMidY < bounds.height - 4
                let isTrafficLight = (localMidX < 95 && localMidY < 95 && rect.width <= 26 && rect.height <= 26)
                if inBounds && !isTrafficLight {
                    let label = readAxLabel(elem, role: role)
                    let shortRole = shortAxRole(role)
                    let keep = !label.isEmpty ||
                        role == "AXTextField" || role == "AXSearchField" ||
                        role == "AXTextArea" || role == "AXComboBox"
                    if keep {
                        let modelRect = geometry.globalToModel(rect)
                        let mcx = Int(modelRect.midX.rounded())
                        let mcy = Int(modelRect.midY.rounded())
                        let dedupKey = "\(shortRole)|\(label)|\(mcx / 12)|\(mcy / 12)"
                        if seenKeys.insert(dedupKey).inserted {
                            rawItems.append((shortRole, label, modelRect))
                        }
                    }
                }
            }

            if depth < maxDepth {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(elem, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement] {
                    for child in children.prefix(56) {
                        if queue.count >= maxVisited * 2 { break }
                        queue.append((child, depth + 1))
                    }
                }
            }
        }

        if bestWebArea != nil, let addr = addressBarCandidate, rawItems.count < maxItems {
            rawItems.append(addr)
        }

        // Sort into clean visual reading order (28px vertical bands, left-to-right)
        // so `[1] [2] [3] ...` increment naturally across toolbars and menus!
        rawItems.sort { a, b in
            let bandA = Int(a.rect.midY) / 28
            let bandB = Int(b.rect.midY) / 28
            if bandA != bandB { return bandA < bandB }
            return a.rect.midX < b.rect.midX
        }

        return rawItems.enumerated().map { idx, item in
            SkyAxElement(
                id: idx + 1,
                role: item.role,
                label: item.label,
                rect: item.rect
            )
        }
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

    private static func readSystemContext(
        geometry: SkyDisplayGeometry
    ) -> SystemContext {
        let globalLoc = CGEvent(source: nil)?.location ?? .zero
        let modelLoc = geometry.globalToModel(globalLoc)
        let myPID = ProcessInfo.processInfo.processIdentifier
        let front = NSWorkspace.shared.frontmostApplication
        let resolvedTarget = Self.resolveTopmostExternalApp()
        let targetPID: pid_t? = resolvedTarget?.pid ?? front?.processIdentifier
        let appName = resolvedTarget?.name ?? front?.localizedName ?? ""

        var focusedRole = ""
        var windowTitle = ""
        var axBoxes: [SkyAxElement] = []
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
                    axBoxes = collectVisibleAxElements(
                        window: winElem,
                        geometry: geometry
                    )
                }
            }
        }

        let secure = IsSecureEventInputEnabled() ||
            focusedRole == "AXSecureTextField" ||
            appName.localizedCaseInsensitiveContains("1Password") ||
            appName.localizedCaseInsensitiveContains("Passwords") ||
            appName.localizedCaseInsensitiveContains("Keychain")

        let safeBoxes = secure ? [] : axBoxes
        let formattedAx = secure ? "" : formatAxElements(safeBoxes, maxBytes: 900)
        // Ensure visual Set-of-Mark badges match the EXACT entries serialized in AX=[...]!
        let emittedCount = formattedAx.isEmpty ? 0 : formattedAx.components(separatedBy: "; ").count
        let visibleBoxes = emittedCount > 0 ? Array(safeBoxes.prefix(emittedCount)) : []

        return SystemContext(
            cursorX: Double(modelLoc.x),
            cursorY: Double(modelLoc.y),
            frontApp: appName,
            windowTitle: windowTitle,
            focusedRole: focusedRole,
            axElements: formattedAx,
            axBoxes: visibleBoxes,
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
