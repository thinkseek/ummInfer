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
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .ignoresSafeArea()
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
        window?.orderOut(nil)
        window = nil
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
