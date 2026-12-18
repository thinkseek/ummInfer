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
    /// Synchronously tracks Sky's latest synthetic cursor position inside the
    /// CGEventTap C callback so macOS WindowServer untagged follow-up `mouseMoved`
    /// events or tiny optical-mouse jitter around the AI's current drag tip NEVER
    /// false-trigger `user_mouse_move` and kill an active drawing batch.
    final class SyncMotionState: @unchecked Sendable {
        private let lock = NSLock()
        private var lastSyntheticPoint: CGPoint?
        private var lastSyntheticUptime: TimeInterval = 0

        func recordSynthetic(at point: CGPoint, uptime: TimeInterval) {
            lock.lock()
            lastSyntheticPoint = point
            lastSyntheticUptime = uptime
            lock.unlock()
        }

        func reset() {
            lock.lock()
            lastSyntheticPoint = nil
            lastSyntheticUptime = 0
            lock.unlock()
        }

        func shouldIgnoreUntaggedMouseMove(at location: CGPoint, uptime: TimeInterval) -> Bool {
            lock.lock()
            let synPt = lastSyntheticPoint
            let synTime = lastSyntheticUptime
            lock.unlock()
            guard let synPt else { return false }
            let dt = uptime - synTime
            let dist = hypot(location.x - synPt.x, location.y - synPt.y)
            // WindowServer emits untagged mouseMoved events near the synthetic
            // cursor tip during & right after AI warps/drags; ignore anything
            // within 65 px of the synthetic tip (or within 220 ms & < 120 px).
            if dist <= 65.0 { return true }
            if dt >= 0 && dt <= 0.22 && dist <= 120.0 { return true }
            return false
        }

        func latestSyntheticPoint() -> CGPoint? {
            lock.lock()
            let pt = lastSyntheticPoint
            lock.unlock()
            return pt
        }
    }

    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var lastEscapeTime: TimeInterval = 0
    private var lastMousePoint: CGPoint?
    private var isAgentExecuting: Bool = false
    private var onInterrupt: (@MainActor (String) -> Void)?
    let syncMotion = SyncMotionState()

    func setAgentExecuting(_ executing: Bool) {
        isAgentExecuting = executing
        if executing {
            let cur = CGEvent(source: nil)?.location
            lastMousePoint = cur
            if let cur {
                syncMotion.recordSynthetic(at: cur, uptime: ProcessInfo.processInfo.systemUptime)
            }
        } else {
            syncMotion.reset()
        }
    }

    func start(onInterrupt: @escaping @MainActor (String) -> Void) {
        stop()
        self.onInterrupt = onInterrupt

        let mask: CGEventMask =
            (1 << CGEventType.keyDown.rawValue) |
            (1 << CGEventType.leftMouseDown.rawValue) |
            (1 << CGEventType.rightMouseDown.rawValue) |
            (1 << CGEventType.mouseMoved.rawValue) |
            (1 << CGEventType.leftMouseDragged.rawValue) |
            (1 << CGEventType.leftMouseUp.rawValue)

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: { _, type, event, userInfo in
                guard let userInfo else { return Unmanaged.passUnretained(event) }
                let guardObj = Unmanaged<SkyHumanPriorityGuard>.fromOpaque(userInfo)
                    .takeUnretainedValue()
                let now = ProcessInfo.processInfo.systemUptime
                let pt = event.location
                // Record Sky's own synthesized mouse motion synchronously so
                // WindowServer untagged follow-ups never look like a human jump!
                if event.getIntegerValueField(.eventSourceUserData) == kSkySyntheticEventTag {
                    if type == .mouseMoved || type == .leftMouseDown ||
                        type == .leftMouseDragged || type == .leftMouseUp ||
                        type == .rightMouseDown {
                        guardObj.syncMotion.recordSynthetic(at: pt, uptime: now)
                    }
                    return Unmanaged.passUnretained(event)
                }
                // Only observe leftMouseDragged/leftMouseUp for synthetic tracking above.
                if type == .leftMouseDragged || type == .leftMouseUp {
                    return Unmanaged.passUnretained(event)
                }
                if type == .mouseMoved &&
                    guardObj.syncMotion.shouldIgnoreUntaggedMouseMove(at: pt, uptime: now) {
                    return Unmanaged.passUnretained(event)
                }
                let keyCode = (type == .keyDown)
                    ? event.getIntegerValueField(.keyboardEventKeycode)
                    : -1
                Task { @MainActor in
                    guardObj.handlePhysicalEvent(type: type, keyCode: keyCode, location: pt, uptime: now)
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
        syncMotion.reset()
    }

    private func handlePhysicalEvent(
        type: CGEventType,
        keyCode: Int64,
        location: CGPoint,
        uptime now: TimeInterval
    ) {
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
            if syncMotion.shouldIgnoreUntaggedMouseMove(at: location, uptime: now) {
                lastMousePoint = location
                return
            }
            let anchor = syncMotion.latestSyntheticPoint() ?? lastMousePoint
            if let prev = anchor {
                if hypot(location.x - prev.x, location.y - prev.y) > 55.0 {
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
