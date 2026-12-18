// SPDX-License-Identifier: Apache-2.0
// Transparent click-through screen overlay for AI virtual cursor + Ink
// annotations (`circle`, `rect`, `label`) plus floating Guardian approval card.

import AppKit
import SwiftUI

enum SkyAnnotation: Identifiable {
    case circle(id: UUID = UUID(), center: CGPoint, radius: CGFloat, label: String?)
    case rect(id: UUID = UUID(), rect: CGRect, label: String?)
    case label(id: UUID = UUID(), point: CGPoint, text: String)

    var id: UUID {
        switch self {
        case .circle(let id, _, _, _): return id
        case .rect(let id, _, _): return id
        case .label(let id, _, _): return id
        }
    }
}

@MainActor
final class SkyOverlayState: ObservableObject {
    @Published var cursorPosition: CGPoint?
    @Published var cursorPulse: Bool = false
    @Published var annotations: [SkyAnnotation] = []
    @Published var statusBadge: String = ""
    @Published var isExecuting: Bool = false
    @Published var isThinking: Bool = false
    @Published var isHearingSound: Bool = false
    @Published var isUserSpeaking: Bool = false
    @Published var micLevel: Double = 0.0
    @Published var livePartialCaption: String = ""
    @Published var bubbles: [SkyLogEntry] = []
    @Published var isOverlayActive: Bool = false
    @Published var pillPulse: Bool = false
    @Published var liveNotice: String = ""
}

/// Tiny 4-bar voice level meter (~14pt wide) shared by the composer, caption pill,
/// and floating desktop overlay pill.
struct MiniVoiceBarsView: View {
    let level: Double
    let isActive: Bool
    var activeColor: Color = Color(red: 0.17, green: 0.70, blue: 0.64)
    var idleColor: Color = Color.secondary.opacity(0.32)

    private static let weights: [Double] = [0.54, 1.0, 0.76, 0.46]

    var body: some View {
        let clamped = min(max(level, 0.0), 1.0)
        let active = isActive || clamped > 0.045
        let effective = active ? max(clamped, 0.22) : 0.0
        HStack(alignment: .center, spacing: 2) {
            ForEach(0..<4, id: \.self) { idx in
                let h = active
                    ? 3.0 + CGFloat(min(1.0, effective * Self.weights[idx] * 1.18)) * 9.0
                    : 3.0
                Capsule()
                    .fill(active ? activeColor : idleColor)
                    .frame(width: 2, height: max(3, min(12, h)))
            }
        }
        .frame(width: 14, height: 12)
        .animation(.spring(response: 0.16, dampingFraction: 0.68), value: clamped)
        .animation(.easeOut(duration: 0.18), value: active)
    }
}

private struct SkyOverlayCanvasView: View {
    @ObservedObject var state: SkyOverlayState
    let screenHeight: CGFloat

    private var dotColor: Color {
        if state.isExecuting { return .orange }
        if state.isThinking { return Color(red: 0.17, green: 0.70, blue: 0.64) }
        if state.isUserSpeaking || state.isHearingSound { return Color(red: 0.25, green: 0.85, blue: 0.65) }
        return Color.white.opacity(0.6)
    }

    private var showVoice: Bool {
        state.isHearingSound || state.isUserSpeaking || !state.livePartialCaption.isEmpty
    }

    private var hasDanmakuContent: Bool {
        showVoice || !state.liveNotice.isEmpty || !state.bubbles.isEmpty || !state.statusBadge.isEmpty
    }

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.clear

            ForEach(state.annotations) { item in
                switch item {
                case .circle(_, let center, let radius, let label):
                    ZStack {
                        Circle()
                            .stroke(Color.cyan, lineWidth: 3)
                            .background(Circle().fill(Color.cyan.opacity(0.12)))
                            .frame(width: radius * 2, height: radius * 2)
                        if let label, !label.isEmpty {
                            Text(label)
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Capsule().fill(Color.black.opacity(0.75)))
                                .offset(y: radius + 16)
                        }
                    }
                    .position(x: center.x, y: center.y)

                case .rect(_, let rect, let label):
                    ZStack(alignment: .topLeading) {
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(Color.cyan, lineWidth: 3)
                            .background(RoundedRectangle(cornerRadius: 8).fill(Color.cyan.opacity(0.10)))
                            .frame(width: rect.width, height: rect.height)
                        if let label, !label.isEmpty {
                            Text(label)
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Capsule().fill(Color.black.opacity(0.78)))
                                .offset(y: -24)
                        }
                    }
                    .position(x: rect.midX, y: rect.midY)

                case .label(_, let pt, let text):
                    Text(text)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Capsule().fill(Color.cyan.opacity(0.92)))
                        .shadow(radius: 4)
                        .position(x: pt.x, y: pt.y)
                }
            }

            // Virtual AI Blossom cursor ring (distinct from physical macOS cursor).
            if let pt = state.cursorPosition {
                ZStack {
                    Circle()
                        .stroke(Color.cyan, lineWidth: state.cursorPulse ? 4 : 2.5)
                        .background(Circle().fill(Color.cyan.opacity(state.cursorPulse ? 0.35 : 0.16)))
                        .frame(
                            width: state.cursorPulse ? 34 : 22,
                            height: state.cursorPulse ? 34 : 22
                        )
                        .animation(.easeOut(duration: 0.14), value: state.cursorPulse)
                    Circle()
                        .fill(Color.white)
                        .frame(width: 6, height: 6)
                }
                .position(x: pt.x, y: pt.y)
            }

            // Bottom-right interactive floating danmaku stream (click-through,
            // invisible to ScreenCaptureKit via sharingType = .none).
            // Never renders long thinking cards — keeps bubbles compact & crisp.
            if hasDanmakuContent {
                VStack(alignment: .trailing, spacing: 6) {
                    Spacer()
                    HStack {
                        Spacer()
                        VStack(alignment: .trailing, spacing: 6) {
                            statusHeaderPill

                            ForEach(state.bubbles.suffix(4)) { item in
                                SkyDanmakuBubbleRow(entry: item)
                                    .transition(.move(edge: .bottom).combined(with: .opacity))
                            }

                            if showVoice {
                                liveVoiceDanmakuRow
                                    .transition(.move(edge: .bottom).combined(with: .opacity))
                            }
                        }
                        .frame(maxWidth: 360, alignment: .trailing)
                        .opacity(state.isOverlayActive ? 1.0 : 0.78)
                        .animation(.easeOut(duration: 0.18), value: state.bubbles.count)
                        .animation(.easeOut(duration: 0.18), value: showVoice)
                        .animation(.easeOut(duration: 0.25), value: state.isOverlayActive)
                    }
                }
                .padding(.trailing, 20)
                .padding(.bottom, 48)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .ignoresSafeArea()
    }

    private var statusHeaderPill: some View {
        HStack(alignment: .center, spacing: 7) {
            Circle()
                .fill(dotColor)
                .frame(width: 6.5, height: 6.5)

            if !state.liveNotice.isEmpty {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(Color(red: 0.25, green: 0.85, blue: 0.65))
                Text(state.liveNotice)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.white.opacity(0.95))
                    .lineLimit(1)
                    .truncationMode(.tail)
            } else {
                Text(
                    state.isThinking
                        ? "Sky · 思考中…"
                        : (state.statusBadge.isEmpty ? "Sky" : "Sky · \(state.statusBadge)")
                )
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.white.opacity(0.90))
                .lineLimit(1)
            }
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 5)
        .background(
            Capsule()
                .fill(Color(red: 0.08, green: 0.09, blue: 0.12).opacity(0.80))
                .overlay(
                    Capsule()
                        .stroke(
                            state.pillPulse
                                ? Color(red: 0.25, green: 0.85, blue: 0.65).opacity(0.70)
                                : Color.white.opacity(0.16),
                            lineWidth: state.pillPulse ? 1.5 : 1
                        )
                )
        )
        .scaleEffect(state.pillPulse ? 1.03 : 1.0)
        .animation(.spring(response: 0.22, dampingFraction: 0.68), value: state.pillPulse)
        .shadow(color: .black.opacity(0.28), radius: 8, x: 0, y: 3)
    }

    private var liveVoiceDanmakuRow: some View {
        HStack(alignment: .center, spacing: 8) {
            MiniVoiceBarsView(
                level: state.micLevel,
                isActive: state.isUserSpeaking || state.isHearingSound,
                activeColor: Color(red: 0.25, green: 0.85, blue: 0.65),
                idleColor: Color.white.opacity(0.32)
            )
            Text(
                !state.livePartialCaption.isEmpty
                    ? state.livePartialCaption
                    : (state.isUserSpeaking ? "正在听…" : "听到声音…")
            )
            .font(.system(size: 12.5, weight: .medium))
            .foregroundStyle(.white.opacity(0.95))
            .lineLimit(2)
            .truncationMode(.head)
            .multilineTextAlignment(.leading)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(Color(red: 0.07, green: 0.22, blue: 0.26).opacity(0.86))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .stroke(Color(red: 0.25, green: 0.85, blue: 0.65).opacity(0.55), lineWidth: 1)
                )
        )
        .shadow(color: .black.opacity(0.30), radius: 10, x: 0, y: 4)
        .frame(maxWidth: 320, alignment: .trailing)
    }
}

private struct SkyDanmakuBubbleRow: View {
    let entry: SkyLogEntry

    var body: some View {
        let isUser = entry.role == .user
        let isAction = entry.role == .action
        let isGuardian = entry.role == .guardian
        let cleanText = entry.text
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        Group {
            if isAction {
                HStack(alignment: .center, spacing: 6) {
                    Image(systemName: "cursorarrow.click")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(Color(red: 0.72, green: 0.82, blue: 0.96).opacity(0.85))
                    Text(cleanText)
                        .font(.system(size: 11, weight: .regular, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.86))
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(
                    Capsule()
                        .fill(Color(red: 0.11, green: 0.12, blue: 0.16).opacity(0.78))
                        .overlay(Capsule().stroke(Color.white.opacity(0.14), lineWidth: 1))
                )
                .shadow(color: .black.opacity(0.24), radius: 6, x: 0, y: 2)
                .frame(maxWidth: 320, alignment: .trailing)
            } else {
                HStack(alignment: .top, spacing: 6) {
                    if isGuardian {
                        Image(systemName: "shield.lefthalf.filled")
                            .font(.system(size: 10.5))
                            .foregroundStyle(.orange)
                            .padding(.top, 2)
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        Text(labelText)
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(labelColor)
                        Text(cleanText)
                            .font(.system(size: 12.5, weight: .regular))
                            .foregroundStyle(.white.opacity(0.95))
                            .lineLimit(3)
                            .truncationMode(.tail)
                            .multilineTextAlignment(.leading)
                    }
                }
                .padding(.horizontal, 11)
                .padding(.vertical, 7)
                .background(
                    RoundedRectangle(cornerRadius: 13, style: .continuous)
                        .fill(backgroundColor)
                        .overlay(
                            RoundedRectangle(cornerRadius: 13, style: .continuous)
                                .stroke(borderColor, lineWidth: 1)
                        )
                )
                .shadow(color: .black.opacity(0.32), radius: 9, x: 0, y: 3)
                .frame(maxWidth: isUser ? 290 : 350, alignment: isUser ? .trailing : .leading)
            }
        }
    }

    private var labelText: String {
        switch entry.role {
        case .user: return "YOU"
        case .assistant: return "SKY"
        case .action: return "ACTION"
        case .guardian: return "GUARDIAN"
        case .system: return "SYSTEM"
        }
    }

    private var labelColor: Color {
        switch entry.role {
        case .user: return Color(red: 0.68, green: 0.88, blue: 1.0)
        case .assistant: return Color(red: 0.25, green: 0.85, blue: 0.75)
        case .action: return Color.white.opacity(0.65)
        case .guardian: return .orange
        case .system: return .white.opacity(0.60)
        }
    }

    private var backgroundColor: Color {
        switch entry.role {
        case .user: return Color(red: 0.10, green: 0.26, blue: 0.50).opacity(0.84)
        case .assistant: return Color(red: 0.08, green: 0.10, blue: 0.14).opacity(0.84)
        case .action: return Color(red: 0.11, green: 0.12, blue: 0.16).opacity(0.80)
        case .guardian: return Color(red: 0.30, green: 0.15, blue: 0.04).opacity(0.86)
        case .system: return Color.black.opacity(0.68)
        }
    }

    private var borderColor: Color {
        switch entry.role {
        case .user: return Color(red: 0.35, green: 0.62, blue: 1.0).opacity(0.42)
        case .assistant: return Color.white.opacity(0.16)
        case .action: return Color.white.opacity(0.14)
        case .guardian: return Color.orange.opacity(0.62)
        case .system: return Color.white.opacity(0.16)
        }
    }
}

@MainActor
final class SkyOverlayController {
    let state = SkyOverlayState()
    private var window: NSWindow?
    private var clearCursorTask: Task<Void, Never>?
    private var idleFadeTask: Task<Void, Never>?
    private var pulseNoticeTask: Task<Void, Never>?
    private var lastContentSignature: String = ""
    var displayGeometry: SkyDisplayGeometry = SkyDisplayGeometry.mainDisplay(spec: .default)

    private func resolveOverlayScreen() -> NSScreen? {
        let targetID = displayGeometry.displayID
        return NSScreen.screens.first { screen in
            let num = (screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value
            return num == targetID
        } ?? NSScreen.screens.first ?? NSScreen.main
    }

    func updateDisplayGeometry(_ geometry: SkyDisplayGeometry) {
        let changed = (displayGeometry.displayID != geometry.displayID ||
                       displayGeometry.bounds != geometry.bounds)
        displayGeometry = geometry
        if changed, let win = window, let screen = resolveOverlayScreen() {
            win.setFrame(screen.frame, display: true)
            win.contentView = NSHostingView(
                rootView: SkyOverlayCanvasView(
                    state: state,
                    screenHeight: screen.frame.height
                )
            )
        }
    }

    func show() {
        if window != nil {
            window?.orderFrontRegardless()
            return
        }
        guard let screen = resolveOverlayScreen() else { return }
        let win = NSWindow(
            contentRect: screen.frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        win.isOpaque = false
        win.backgroundColor = .clear
        win.hasShadow = false
        win.ignoresMouseEvents = true
        win.level = .screenSaver
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        // Excluded from ScreenCaptureKit screenshots so the VLM never loops on its own ink.
        win.sharingType = .none
        win.contentView = NSHostingView(
            rootView: SkyOverlayCanvasView(
                state: state,
                screenHeight: screen.frame.height
            )
        )
        win.orderFrontRegardless()
        window = win
    }

    func hide() {
        clearCursorTask?.cancel()
        clearCursorTask = nil
        idleFadeTask?.cancel()
        idleFadeTask = nil
        pulseNoticeTask?.cancel()
        pulseNoticeTask = nil
        lastContentSignature = ""
        state.cursorPosition = nil
        state.annotations.removeAll()
        state.statusBadge = ""
        state.isExecuting = false
        state.isThinking = false
        state.isHearingSound = false
        state.isUserSpeaking = false
        state.micLevel = 0.0
        state.livePartialCaption = ""
        state.bubbles.removeAll()
        state.isOverlayActive = false
        state.pillPulse = false
        state.liveNotice = ""
        window?.orderOut(nil)
        window = nil
    }

    func updateBubbles(
        _ logs: [SkyLogEntry],
        status: String,
        isExecuting: Bool,
        isThinking: Bool = false,
        thinkingPreview: String = "",
        micLevel: Double = 0.0,
        isHearingSound: Bool = false,
        isUserSpeaking: Bool = false,
        livePartialCaption: String = ""
    ) {
        _ = thinkingPreview
        if window == nil { show() }
        // Exclude system rows and thinking-only empty assistant placeholders so
        // the bottom-right danmaku stream stays crisp with zero thinking cards.
        let filtered = logs.filter {
            $0.role != .system && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        let recent = Array(filtered.suffix(4))

        state.statusBadge = status
        state.isExecuting = isExecuting
        state.isThinking = isThinking
        state.micLevel = micLevel
        state.isHearingSound = isHearingSound
        state.isUserSpeaking = isUserSpeaking
        state.livePartialCaption = livePartialCaption
        state.bubbles = recent

        let isBusy = isExecuting || isThinking || isHearingSound || isUserSpeaking || !livePartialCaption.isEmpty
        let tailText = recent.last?.text ?? ""
        let signature = "\(status)|\(recent.count)|\(tailText)|\(livePartialCaption)"
        if isBusy {
            idleFadeTask?.cancel()
            idleFadeTask = nil
            state.isOverlayActive = true
            lastContentSignature = signature
        } else if signature != lastContentSignature {
            lastContentSignature = signature
            state.isOverlayActive = true
            scheduleIdleFade()
        } else if state.isOverlayActive && idleFadeTask == nil {
            scheduleIdleFade()
        }
    }

    func updateAudioLevel(
        _ level: Double,
        isHearingSound: Bool,
        isUserSpeaking: Bool,
        livePartialCaption: String
    ) {
        state.micLevel = level
        state.isHearingSound = isHearingSound
        state.isUserSpeaking = isUserSpeaking
        state.livePartialCaption = livePartialCaption
        if isHearingSound || isUserSpeaking || !livePartialCaption.isEmpty {
            if window == nil { show() }
            idleFadeTask?.cancel()
            idleFadeTask = nil
            state.isOverlayActive = true
        } else if !state.isExecuting && !state.isThinking && state.isOverlayActive && idleFadeTask == nil {
            scheduleIdleFade()
        }
    }

    func pulseLiveInputNotice(_ notice: String) {
        if window == nil { show() }
        idleFadeTask?.cancel()
        idleFadeTask = nil
        state.liveNotice = notice
        state.pillPulse = true
        state.isOverlayActive = true
        pulseNoticeTask?.cancel()
        pulseNoticeTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 220_000_000)
            guard !Task.isCancelled, let self else { return }
            self.state.pillPulse = false
            try? await Task.sleep(nanoseconds: 2_200_000_000)
            guard !Task.isCancelled else { return }
            self.state.liveNotice = ""
            if !self.state.isExecuting && !self.state.isThinking &&
                !self.state.isHearingSound && !self.state.isUserSpeaking &&
                self.state.livePartialCaption.isEmpty {
                self.scheduleIdleFade()
            }
        }
    }

    private func scheduleIdleFade() {
        idleFadeTask?.cancel()
        idleFadeTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 7_000_000_000)
            guard !Task.isCancelled, let self else { return }
            self.idleFadeTask = nil
            if !self.state.isExecuting && !self.state.isThinking &&
                !self.state.isHearingSound && !self.state.isUserSpeaking &&
                self.state.livePartialCaption.isEmpty &&
                self.state.liveNotice.isEmpty {
                self.state.isOverlayActive = false
            }
        }
    }

    func moveCursor(to point: CGPoint) {
        if window == nil { show() }
        state.cursorPosition = displayGeometry.globalToOverlayLocal(point)
        clearCursorTask?.cancel()
        clearCursorTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            guard !Task.isCancelled else { return }
            self?.state.cursorPosition = nil
        }
    }

    func pulseCursor(at point: CGPoint) {
        moveCursor(to: point)
        state.cursorPulse = true
        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 180_000_000)
            self?.state.cursorPulse = false
        }
    }

    func addAnnotation(_ annotation: SkyAnnotation) {
        if window == nil { show() }
        let local: SkyAnnotation
        switch annotation {
        case .circle(let id, let center, let radius, let label):
            local = .circle(id: id, center: displayGeometry.globalToOverlayLocal(center), radius: radius, label: label)
        case .rect(let id, let rect, let label):
            let locOrigin = displayGeometry.globalToOverlayLocal(rect.origin)
            local = .rect(id: id, rect: CGRect(origin: locOrigin, size: rect.size), label: label)
        case .label(let id, let pt, let text):
            local = .label(id: id, point: displayGeometry.globalToOverlayLocal(pt), text: text)
        }
        state.annotations.append(local)
    }

    func clearAnnotations() {
        state.annotations.removeAll()
    }
}
