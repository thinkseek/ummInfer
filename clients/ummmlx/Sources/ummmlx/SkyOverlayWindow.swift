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
    @Published var thinkingPreview: String = ""
    @Published var isHearingSound: Bool = false
    @Published var isUserSpeaking: Bool = false
    @Published var micLevel: Double = 0.0
    @Published var livePartialCaption: String = ""
    @Published var latestSummary: String = ""
    @Published var latestIsAction: Bool = false
    @Published var isPillVisible: Bool = false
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

    private var hasPillContent: Bool {
        showVoice || !state.liveNotice.isEmpty || state.isThinking || !state.latestSummary.isEmpty || !state.statusBadge.isEmpty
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

            // Single sleek frosted Dynamic-Island pill (click-through,
            // invisible to ScreenCaptureKit via sharingType = .none).
            if hasPillContent {
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        overlayPill
                            .opacity(state.isPillVisible ? 1.0 : 0.0)
                            .scaleEffect(state.isPillVisible ? 1.0 : 0.96, anchor: .bottomTrailing)
                            .animation(.easeOut(duration: 0.25), value: state.isPillVisible)
                    }
                }
                .padding(.trailing, 20)
                .padding(.bottom, 44)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .ignoresSafeArea()
    }

    private var overlayPill: some View {
        HStack(alignment: .center, spacing: 8) {
            Circle()
                .fill(dotColor)
                .frame(width: 6.5, height: 6.5)

            if showVoice {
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
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(.white.opacity(0.94))
                .lineLimit(1)
                .truncationMode(.head)
            } else if !state.liveNotice.isEmpty {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Color(red: 0.25, green: 0.85, blue: 0.65))
                Text(state.liveNotice)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.white.opacity(0.95))
                    .lineLimit(1)
                    .truncationMode(.tail)
            } else if state.isThinking {
                Image(systemName: "sparkles")
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(Color(red: 0.25, green: 0.80, blue: 0.74))
                Text(state.thinkingPreview.isEmpty ? "思考中…" : state.thinkingPreview)
                    .font(.system(size: 11.5, weight: .regular))
                    .foregroundStyle(.white.opacity(0.86))
                    .lineLimit(2)
                    .truncationMode(.tail)
            } else if !state.latestSummary.isEmpty {
                if state.latestIsAction {
                    Image(systemName: "cursorarrow.click")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(.white.opacity(0.65))
                }
                Text(state.latestSummary)
                    .font(.system(size: 12, weight: .regular))
                    .foregroundStyle(.white.opacity(0.92))
                    .lineLimit(1)
                    .truncationMode(.tail)
            } else {
                Text("Sky · \(state.statusBadge)")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.white.opacity(0.86))
                    .lineLimit(1)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .frame(maxWidth: 300, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color(red: 0.08, green: 0.09, blue: 0.11).opacity(0.84))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(
                            state.pillPulse
                                ? Color(red: 0.25, green: 0.85, blue: 0.65).opacity(0.65)
                                : Color.white.opacity(0.14),
                            lineWidth: state.pillPulse ? 1.5 : 1
                        )
                )
        )
        .scaleEffect(state.pillPulse ? 1.03 : 1.0)
        .animation(.spring(response: 0.24, dampingFraction: 0.65), value: state.pillPulse)
        .shadow(color: .black.opacity(0.30), radius: 12, x: 0, y: 4)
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

    func show() {
        if window != nil {
            window?.orderFrontRegardless()
            return
        }
        guard let screen = NSScreen.main else { return }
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
        state.thinkingPreview = ""
        state.isHearingSound = false
        state.isUserSpeaking = false
        state.micLevel = 0.0
        state.livePartialCaption = ""
        state.latestSummary = ""
        state.latestIsAction = false
        state.isPillVisible = false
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
        if window == nil { show() }
        let latest = logs.last {
            $0.role != .system && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        let summary: String
        if let latest {
            summary = latest.text
                .replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            summary = ""
        }

        state.statusBadge = status
        state.isExecuting = isExecuting
        state.isThinking = isThinking
        state.thinkingPreview = thinkingPreview
        state.micLevel = micLevel
        state.isHearingSound = isHearingSound
        state.isUserSpeaking = isUserSpeaking
        state.livePartialCaption = livePartialCaption
        state.latestSummary = summary
        state.latestIsAction = latest?.role == .action

        let isBusy = isExecuting || isThinking || isHearingSound || isUserSpeaking || !livePartialCaption.isEmpty
        let signature = "\(status)|\(summary)|\(thinkingPreview)|\(livePartialCaption)"
        if isBusy {
            idleFadeTask?.cancel()
            idleFadeTask = nil
            state.isPillVisible = true
            lastContentSignature = signature
        } else if signature != lastContentSignature {
            lastContentSignature = signature
            state.isPillVisible = true
            scheduleIdleFade()
        } else if state.isPillVisible && idleFadeTask == nil {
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
            state.isPillVisible = true
        } else if !state.isExecuting && !state.isThinking && state.isPillVisible && idleFadeTask == nil {
            scheduleIdleFade()
        }
    }

    func pulseLiveInputNotice(_ notice: String) {
        if window == nil { show() }
        idleFadeTask?.cancel()
        idleFadeTask = nil
        state.liveNotice = notice
        state.pillPulse = true
        state.isPillVisible = true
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
                self.state.isPillVisible = false
            }
        }
    }

    func moveCursor(to point: CGPoint) {
        if window == nil { show() }
        state.cursorPosition = point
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
        state.annotations.append(annotation)
    }

    func clearAnnotations() {
        state.annotations.removeAll()
    }
}
