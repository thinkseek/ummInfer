// SPDX-License-Identifier: Apache-2.0
// Human-priority physical input guard (Skydive-style CGEventTap).
// Whenever the user physically moves the mouse, clicks, presses a key during AI
// execution, or double-taps Escape (kVK_Escape 0x35 within 450 ms), Sky
// yields control immediately.

import Carbon.HIToolbox
import CoreGraphics
import Foundation

@MainActor
final class SkyHumanPriorityGuard {
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var lastEscapeTime: TimeInterval = 0
    private var lastMousePoint: CGPoint?
    private var isAgentExecuting: Bool = false
    private var onInterrupt: (@MainActor (String) -> Void)?

    func setAgentExecuting(_ executing: Bool) {
        isAgentExecuting = executing
        if executing {
            lastMousePoint = CGEvent(source: nil)?.location
        }
    }

    func start(onInterrupt: @escaping @MainActor (String) -> Void) {
        stop()
        self.onInterrupt = onInterrupt

        let mask: CGEventMask =
            (1 << CGEventType.keyDown.rawValue) |
            (1 << CGEventType.leftMouseDown.rawValue) |
            (1 << CGEventType.rightMouseDown.rawValue) |
            (1 << CGEventType.mouseMoved.rawValue)

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: { _, type, event, userInfo in
                guard let userInfo else { return Unmanaged.passUnretained(event) }
                // Ignore Sky's own synthesized CGEvent traffic.
                if event.getIntegerValueField(.eventSourceUserData) == kSkySyntheticEventTag {
                    return Unmanaged.passUnretained(event)
                }
                let keyCode = (type == .keyDown)
                    ? event.getIntegerValueField(.keyboardEventKeycode)
                    : -1
                let pt = event.location
                let guardObj = Unmanaged<SkyHumanPriorityGuard>.fromOpaque(userInfo)
                    .takeUnretainedValue()
                Task { @MainActor in
                    guardObj.handlePhysicalEvent(type: type, keyCode: keyCode, location: pt)
                }
                return Unmanaged.passUnretained(event)
            },
            userInfo: selfPtr
        ) else {
            // Accessibility permission not granted yet; degrade gracefully.
            return
        }

        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        eventTap = tap
        runLoopSource = source
    }

    func stop() {
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
            runLoopSource = nil
        }
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
            eventTap = nil
        }
        onInterrupt = nil
        isAgentExecuting = false
    }

    private func handlePhysicalEvent(
        type: CGEventType,
        keyCode: Int64,
        location: CGPoint
    ) {
        let now = ProcessInfo.processInfo.systemUptime
        if type == .keyDown && keyCode == Int64(kVK_Escape) {
            if now - lastEscapeTime <= 0.45 {
                lastEscapeTime = 0
                onInterrupt?("double_escape")
                return
            }
            lastEscapeTime = now
        }

        guard isAgentExecuting else { return }
        switch type {
        case .leftMouseDown, .rightMouseDown:
            onInterrupt?("user_mouse_click")
        case .keyDown:
            onInterrupt?("user_keyboard_input")
        case .mouseMoved:
            if let prev = lastMousePoint {
                if hypot(location.x - prev.x, location.y - prev.y) > 22.0 {
                    lastMousePoint = location
                    onInterrupt?("user_mouse_move")
                }
            } else {
                lastMousePoint = location
            }
        default:
            break
        }
    }
}
