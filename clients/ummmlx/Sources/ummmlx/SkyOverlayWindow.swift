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
    @Published var bubbles: [SkyLogEntry] = []
}

private struct SkyOverlayCanvasView: View {
    @ObservedObject var state: SkyOverlayState
    let screenHeight: CGFloat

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

            // Floating on-screen dialogue & tool-call bubbles (click-through,
            // invisible to ScreenCaptureKit via sharingType = .none).
            if !state.bubbles.isEmpty || !state.statusBadge.isEmpty {
                VStack(alignment: .trailing, spacing: 8) {
                    Spacer()
                    HStack {
                        Spacer()
                        VStack(alignment: .trailing, spacing: 6) {
                            if !state.statusBadge.isEmpty {
                                HStack(spacing: 6) {
                                    Circle()
                                        .fill(state.isExecuting ? Color.orange : Color.cyan)
                                        .frame(width: 7, height: 7)
                                    Text("Sky · \(state.statusBadge)")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(.white.opacity(0.92))
                                }
                                .padding(.horizontal, 11)
                                .padding(.vertical, 5)
                                .background(
                                    Capsule()
                                        .fill(Color.black.opacity(0.72))
                                        .overlay(
                                            Capsule().stroke(Color.cyan.opacity(0.45), lineWidth: 1)
                                        )
                                )
                            }

                            ForEach(state.bubbles.suffix(5)) { item in
                                SkyFloatingBubbleRow(entry: item)
                                    .transition(.move(edge: .bottom).combined(with: .opacity))
                            }
                        }
                        .frame(maxWidth: 420, alignment: .trailing)
                        .animation(.easeOut(duration: 0.18), value: state.bubbles.count)
                    }
                }
                .padding(.trailing, 22)
                .padding(.bottom, 54)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .ignoresSafeArea()
    }
}

private struct SkyFloatingBubbleRow: View {
    let entry: SkyLogEntry

    var body: some View {
        let isUser = entry.role == .user
        let isAction = entry.role == .action
        let isGuardian = entry.role == .guardian

        HStack(alignment: .top, spacing: 6) {
            if isAction {
                Image(systemName: "wrench.and.screwdriver.fill")
                    .font(.system(size: 11))
                    .foregroundStyle(Color(red: 0.78, green: 0.62, blue: 1.0))
                    .padding(.top, 2)
            } else if isGuardian {
                Image(systemName: "shield.lefthalf.filled")
                    .font(.system(size: 11))
                    .foregroundStyle(.orange)
                    .padding(.top, 2)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(labelText)
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundStyle(labelColor)
                Text(entry.text)
                    .font(.system(size: isAction ? 11.5 : 13, weight: .regular, design: isAction ? .monospaced : .default))
                    .foregroundStyle(.white.opacity(0.96))
                    .lineLimit(5)
                    .multilineTextAlignment(.leading)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(backgroundColor)
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .stroke(borderColor, lineWidth: 1)
                )
        )
        .shadow(color: .black.opacity(0.38), radius: 10, x: 0, y: 4)
        .frame(maxWidth: isUser ? 320 : 410, alignment: isUser ? .trailing : .leading)
    }

    private var labelText: String {
        switch entry.role {
        case .user: return "YOU"
        case .assistant: return "SKY"
        case .action: return "TOOL CALL"
        case .guardian: return "GUARDIAN"
        case .system: return "SYSTEM"
        }
    }

    private var labelColor: Color {
        switch entry.role {
        case .user: return Color(red: 0.68, green: 0.88, blue: 1.0)
        case .assistant: return .cyan
        case .action: return Color(red: 0.82, green: 0.66, blue: 1.0)
        case .guardian: return .orange
        case .system: return .white.opacity(0.65)
        }
    }

    private var backgroundColor: Color {
        switch entry.role {
        case .user: return Color(red: 0.10, green: 0.28, blue: 0.56).opacity(0.84)
        case .assistant: return Color(red: 0.06, green: 0.09, blue: 0.16).opacity(0.84)
        case .action: return Color(red: 0.16, green: 0.08, blue: 0.28).opacity(0.86)
        case .guardian: return Color(red: 0.32, green: 0.16, blue: 0.04).opacity(0.88)
        case .system: return Color.black.opacity(0.68)
        }
    }

    private var borderColor: Color {
        switch entry.role {
        case .user: return Color.blue.opacity(0.55)
        case .assistant: return Color.cyan.opacity(0.42)
        case .action: return Color.purple.opacity(0.62)
        case .guardian: return Color.orange.opacity(0.75)
        case .system: return Color.white.opacity(0.18)
        }
    }
}

@MainActor
final class SkyOverlayController {
    let state = SkyOverlayState()
    private var window: NSWindow?
    private var clearCursorTask: Task<Void, Never>?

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
        state.cursorPosition = nil
        state.annotations.removeAll()
        state.bubbles.removeAll()
        state.statusBadge = ""
        state.isExecuting = false
        window?.orderOut(nil)
        window = nil
    }

    func updateBubbles(_ logs: [SkyLogEntry], status: String, isExecuting: Bool) {
        if window == nil { show() }
        state.bubbles = Array(logs.filter { $0.role != .system }.suffix(5))
        state.statusBadge = status
        state.isExecuting = isExecuting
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
