// SPDX-License-Identifier: Apache-2.0
// Native macOS ScreenCaptureKit continuous screen watcher + AX/SecureInput
// metadata collector for ummInfer Sky (PR #1 `visual_shared` live video feed).

import AppKit
import ApplicationServices
import Carbon.HIToolbox
import CoreGraphics
import Foundation
import ScreenCaptureKit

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
    let cursorX: Double
    let cursorY: Double
    let frontApp: String
    let windowTitle: String
    let focusedRole: String
    let axElements: String
    let axBoxes: [SkyAxElement]
    let secureInput: Bool
    let frameSeq: Int

    init(
        jpegData: Data,
        logicalWidth: Int,
        logicalHeight: Int,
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
        maxWidth: Int = 1280,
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
        maxWidth: Int = 1280,
        jpegQuality: CGFloat = 0.78,
        skipIfUnchanged: Bool = false,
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
        let meta = Self.readSystemContext(screenWidth: logicalW, screenHeight: logicalH)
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

        // Stamp grounding HUD onto the VLM JPEG copy ONLY (never shown on the
        // user's real display): 200px interior cyan coordinate grid + Set-of-Mark
        // `[1]..[N]` badges for visible web/native AX controls + optional magenta
        // `LAST(x,y)` visual-servoing crosshair for post-action click feedback.
        let vlmImage = Self.overlayGroundingHUD(
            cgImage,
            logicalWidth: logicalW,
            logicalHeight: logicalH,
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

    /// Adaptive fast post-action capture: instead of a fixed 1.1 s blind sleep
    /// after `open_app`/`open_url`, polls every 110 ms up to ~840 ms and
    /// returns immediately as soon as the app/window or visual pixels settle,
    /// along with exact ground-truth before-vs-after `SkyActionVisualDiff`!
    func captureSettledFrameAfterAction(
        launchedAppOrURL: Bool,
        baseline: SkyActionBaseline? = nil,
        lastClickPoint: CGPoint? = nil,
        maxWidth: Int = 1280,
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
                skipIfUnchanged: false,
                lastClickPoint: lastClickPoint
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
            .font: NSFont.monospacedSystemFont(ofSize: 8.0, weight: .semibold),
            .foregroundColor: NSColor(calibratedRed: 0.72, green: 0.96, blue: 1.0, alpha: 0.82),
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

        // Top X-axis & Left Y-axis crisp ruler ticks every 200 logical px.
        let rulerAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 9.0, weight: .bold),
            .foregroundColor: NSColor(calibratedWhite: 1.0, alpha: 0.95),
        ]
        var xVal = gridStepX
        while xVal < logicalWidth - 30 {
            let px = CGFloat(xVal) * scaleX
            let label = NSString(string: "\(xVal)")
            let lsz = label.size(withAttributes: rulerAttrs)
            let boxW = lsz.width + 4
            ctx.setFillColor(CGColor(red: 0.05, green: 0.09, blue: 0.16, alpha: 0.74))
            ctx.fill(CGRect(x: px - boxW * 0.5, y: CGFloat(h) - 13, width: boxW, height: 12))
            ctx.setStrokeColor(CGColor(red: 0.30, green: 0.88, blue: 1.0, alpha: 0.82))
            ctx.setLineWidth(1.0)
            ctx.move(to: CGPoint(x: px, y: CGFloat(h)))
            ctx.addLine(to: CGPoint(x: px, y: CGFloat(h) - 15))
            ctx.strokePath()
            label.draw(at: NSPoint(x: px - lsz.width * 0.5, y: CGFloat(h) - 12.5), withAttributes: rulerAttrs)
            xVal += gridStepX
        }
        var yVal = gridStepY
        while yVal < logicalHeight - 25 {
            let py = CGFloat(h) - CGFloat(yVal) * scaleY
            let label = NSString(string: "\(yVal)")
            let lsz = label.size(withAttributes: rulerAttrs)
            ctx.setFillColor(CGColor(red: 0.05, green: 0.09, blue: 0.16, alpha: 0.74))
            ctx.fill(CGRect(x: 1, y: py - 6, width: lsz.width + 5, height: 12))
            ctx.setStrokeColor(CGColor(red: 0.30, green: 0.88, blue: 1.0, alpha: 0.82))
            ctx.setLineWidth(1.0)
            ctx.move(to: CGPoint(x: 0, y: py))
            ctx.addLine(to: CGPoint(x: 8, y: py))
            ctx.strokePath()
            label.draw(at: NSPoint(x: 3, y: py - 5.5), withAttributes: rulerAttrs)
            yVal += gridStepY
        }

        // 2. Set-of-Mark (`1..N`) numbered hitboxes for extracted web/native controls.
        if !axBoxes.isEmpty {
            let badgeAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedSystemFont(ofSize: 9.0, weight: .heavy),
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
        screenWidth: Int,
        screenHeight: Int,
        maxItems: Int = 28
    ) -> [SkyAxElement] {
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
               rect.midY >= 24, rect.midY <= 130 {
                let lbl = readAxLabel(elem, role: role)
                if lbl.localizedCaseInsensitiveContains("address") ||
                    lbl.localizedCaseInsensitiveContains("search") ||
                    lbl.contains("地址") || lbl.contains("搜索") || rect.width >= 360 {
                    addressBarCandidate = ("Txt", lbl.isEmpty ? "AddressBar" : lbl, rect)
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
               rect.width <= CGFloat(screenWidth) * 0.92,
               rect.height <= CGFloat(screenHeight) * 0.85 {
                let cx = Int(rect.midX.rounded())
                let cy = Int(rect.midY.rounded())
                let inBounds = cx >= 4 && cx < screenWidth - 4 && cy >= 4 && cy < screenHeight - 4
                let isTrafficLight = (cx < 95 && cy < 95 && rect.width <= 26 && rect.height <= 26)
                if inBounds && !isTrafficLight {
                    let label = readAxLabel(elem, role: role)
                    let shortRole = shortAxRole(role)
                    let keep = !label.isEmpty ||
                        role == "AXTextField" || role == "AXSearchField" ||
                        role == "AXTextArea" || role == "AXComboBox"
                    if keep {
                        let dedupKey = "\(shortRole)|\(label)|\(cx / 14)|\(cy / 14)"
                        if seenKeys.insert(dedupKey).inserted {
                            rawItems.append((shortRole, label, rect))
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
        screenWidth: Int,
        screenHeight: Int
    ) -> SystemContext {
        let loc = CGEvent(source: nil)?.location ?? .zero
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
                        screenWidth: screenWidth,
                        screenHeight: screenHeight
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
            cursorX: Double(loc.x),
            cursorY: Double(loc.y),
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
