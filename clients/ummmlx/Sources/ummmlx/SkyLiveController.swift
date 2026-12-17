// SPDX-License-Identifier: Apache-2.0
// Real-time Sky Computer-Use session controller for ummmlx:
// - Streams live macOS screen frames into Inkling-2-Mini PR #1 `visual_shared` KV
// - Supports simultaneous continuous voice (16 kHz PCM16 -> /v1/realtime) & typed text
// - Text-only responses (`audio_output: null`, zero TTS latency!)
// - Executes typed `computer.commands` via CGEvent + virtual cursor/Ink overlay
// - Enforces Guardian safety approval cards & human-priority physical interrupt

@preconcurrency import AVFoundation
import AppKit
import Foundation
import SwiftUI

struct SkyLogEntry: Identifiable, Equatable, Sendable {
    enum Role: String, Sendable {
        case user
        case assistant
        case action
        case system
        case guardian
    }
    let id = UUID()
    let role: Role
    var text: String
    let timestamp = Date()
}

struct SkyPendingGuardian: Identifiable, Equatable, Sendable {
    let id: String  // check_id
    let responseID: String
    let reason: String
    let commands: [SkyParsedCommand]
}

struct SkyVisualMemoryHUD: Equatable, Sendable {
    var framesIngested: Int = 0
    var curTokens: Int = 0
    var budgetTokens: Int = 4096
    var compactions: Int = 0
    var evictedTokens: Int = 0
    var overBaseMax: Int = 0
    var lastVisionMs: Double = 0
    var lastCompactMs: Double = 0

    var compactSummary: String {
        "visual_shared: \(framesIngested)f · \(curTokens)/\(budgetTokens) tok · \(compactions) cmp · over=\(overBaseMax)"
    }
}

enum SkyRealtimeWire {
    static func buildModelsURL(baseEndpoint: String) -> URL? {
        guard var comps = URLComponents(string: baseEndpoint) else { return nil }
        if comps.scheme == "ws" { comps.scheme = "http" }
        else if comps.scheme == "wss" { comps.scheme = "https" }
        comps.path = "/v1/models"
        comps.queryItems = nil
        return comps.url
    }

    static func discoverServedModel(baseEndpoint: String) async -> String? {
        guard let url = buildModelsURL(baseEndpoint: baseEndpoint) else { return nil }
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 2.5
        cfg.connectionProxyDictionary = [:]
        let sess = URLSession(configuration: cfg)
        defer { sess.finishTasksAndInvalidate() }
        var req = URLRequest(url: url, timeoutInterval: 2.5)
        req.httpMethod = "GET"
        guard let (data, resp) = try? await sess.data(for: req),
              let http = resp as? HTTPURLResponse,
              (200...299).contains(http.statusCode),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let list = root["data"] as? [[String: Any]],
              let firstID = list.first?["id"] as? String,
              !firstID.isEmpty else {
            return nil
        }
        return firstID
    }

    static func buildWebSocketURL(baseEndpoint: String, model: String) -> URL? {
        guard var comps = URLComponents(string: baseEndpoint) else { return nil }
        if comps.scheme == "http" { comps.scheme = "ws" }
        else if comps.scheme == "https" { comps.scheme = "wss" }
        // Standard local tunnel mapping: HTTP 30002 -> WS 30001; HTTP 43500 -> WS 43501.
        if comps.port == 30002 { comps.port = 30001 }
        else if comps.port == 43500 { comps.port = 43501 }
        comps.path = "/v1/realtime"
        comps.queryItems = [
            URLQueryItem(name: "intent", value: "transcription"),
            URLQueryItem(name: "model", value: model.isEmpty ? "qwen3-unified" : model),
        ]
        return comps.url
    }

    static func encodeJSON(_ obj: [String: Any]) throws -> String {
        let data = try JSONSerialization.data(withJSONObject: obj, options: [])
        return String(decoding: data, as: UTF8.self)
    }

    static func encodeSessionUpdate(
        screenWidth: Int,
        screenHeight: Int,
        visualBudgetTokens: Int = 4096,
        maxSteps: Int = 12,
        silenceMs: Int = 450,
        audioOutputVoice: String? = nil
    ) throws -> String {
        let audioOutput: Any
        if let voice = audioOutputVoice, !voice.isEmpty {
            audioOutput = [
                "voice": voice,
                "playback_ack": true,
            ]
        } else {
            audioOutput = NSNull()
        }
        return try encodeJSON([
            "type": "session.update",
            "session": [
                "input_audio_format": "pcm16",
                "turn_detection": [
                    "type": "server_vad",
                    "silence_ms": silenceMs,
                ],
                "audio_output": audioOutput,
                "max_new_tokens": 256,
                "computer_use": [
                    "enabled": true,
                    "visual_budget_tokens": visualBudgetTokens,
                    "max_steps": maxSteps,
                    "screen_width": screenWidth,
                    "screen_height": screenHeight,
                ],
            ],
        ])
    }

    static func encodeScreenFrame(_ frame: SkyScreenFrame) throws -> String {
        let dataURL = "data:image/jpeg;base64," + frame.jpegData.base64EncodedString()
        var obj: [String: Any] = [
            "type": "input_screen_frame",
            "image": dataURL,
            "width": frame.logicalWidth,
            "height": frame.logicalHeight,
            "cursor_x": frame.cursorX,
            "cursor_y": frame.cursorY,
            "front_app": frame.frontApp,
            "window_title": frame.windowTitle,
            "focused_role": frame.focusedRole,
            "secure_input": frame.secureInput,
            "frame_seq": frame.frameSeq,
        ]
        if !frame.axElements.isEmpty {
            obj["ax_elements"] = frame.axElements
        }
        return try encodeJSON(obj)
    }
}

@MainActor
final class SkyLiveController: ObservableObject {
    @Published var isActive: Bool = false
    @Published var isMicEnabled: Bool = false
    @Published var isVoiceReplyEnabled: Bool = false
    @Published var isExecutingActions: Bool = false
    @Published var status: String = "Idle"
    @Published var draftPrompt: String = ""
    @Published var logs: [SkyLogEntry] = []
    @Published var memoryHUD = SkyVisualMemoryHUD()
    @Published var pendingGuardian: SkyPendingGuardian?
    @Published var lastError: String?
    @Published var latestPreviewImage: NSImage?
    @Published var hasScreenPermission: Bool = SkyScreenCapture.hasScreenRecordingPermission()
    @Published var hasAccessibilityPermission: Bool = SkyDesktopExecutor.hasAccessibilityPermission(prompt: false)
    @Published var resolvedModelName: String = ""

    private let screenCapture = SkyScreenCapture()
    private let executor = SkyDesktopExecutor()
    private let humanGuard = SkyHumanPriorityGuard()
    private let overlay = SkyOverlayController()
    private let audioPlayer = LiveAudioStreamPlayer()
    private var activeScreenW: Int = 1440
    private var activeScreenH: Int = 900
    private var lastEndpoint: String = "http://127.0.0.1:30000"
    private var voiceName: String = "vivian"
    private var activeAudioResponseID: String = ""
    private var permissionPollTask: Task<Void, Never>?

    private var urlSession: URLSession?
    private var wsTask: URLSessionWebSocketTask?
    private var receiveTask: Task<Void, Never>?
    private var audioEngine: AVAudioEngine?
    private var activeAssistantLogID: UUID?
    private var activeAssistantResponseID: String?
    private var assistantBubbleByResponseID: [String: UUID] = [:]
    private var cancelledResponseIDs: Set<String> = []
    private var currentVoicePartialID: UUID?

    var currentEndpoint: String { lastEndpoint }

    func refreshPermissions() {
        let hadScreen = hasScreenPermission
        hasScreenPermission = SkyScreenCapture.hasScreenRecordingPermission()
        hasAccessibilityPermission = SkyDesktopExecutor.hasAccessibilityPermission(prompt: false)
        if isActive && hasScreenPermission && !hadScreen && !screenCapture.isRunning {
            lastError = nil
            startScreenWatcher()
        }
    }

    func requestScreenPermission() {
        _ = SkyScreenCapture.requestScreenRecordingPermission()
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
            NSWorkspace.shared.open(url)
        }
        refreshPermissions()
    }

    func requestAccessibilityPermission() {
        _ = SkyDesktopExecutor.hasAccessibilityPermission(prompt: true)
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
        refreshPermissions()
    }

    private func startScreenWatcher() {
        screenCapture.start(
            intervalSeconds: 1.0,
            onFrame: { [weak self] frame in
                self?.sendScreenFrame(frame)
            },
            onError: { [weak self] err in
                self?.lastError = err
                self?.refreshPermissions()
            }
        )
    }

    func relaunchApp(endpoint: String) {
        let bundlePath = Bundle.main.bundlePath
        guard bundlePath.hasSuffix(".app") else { return }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        proc.arguments = ["-n", bundlePath, "--args", "--auto-sky", "--endpoint", endpoint]
        try? proc.run()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
            NSApp.terminate(nil)
        }
    }

    func start(
        endpoint: String,
        model: String,
        enableMic: Bool = true,
        onResolvedModel: ((String) -> Void)? = nil
    ) {
        stop()
        lastError = nil
        refreshPermissions()

        let screenFrame = NSScreen.main?.frame ?? CGRect(x: 0, y: 0, width: 1440, height: 900)
        let screenW = Int(screenFrame.width)
        let screenH = Int(screenFrame.height)
        self.activeScreenW = screenW
        self.activeScreenH = screenH
        self.lastEndpoint = endpoint
        self.isActive = true
        self.status = "Discovering server model…"

        permissionPollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_500_000_000)
                guard let self, self.isActive else { break }
                self.refreshPermissions()
            }
        }

        Task { [weak self] in
            guard let self else { return }
            let effectiveModel = await SkyRealtimeWire.discoverServedModel(baseEndpoint: endpoint) ?? model
            guard self.isActive else { return }
            self.resolvedModelName = effectiveModel
            onResolvedModel?(effectiveModel)

            guard let wsURL = SkyRealtimeWire.buildWebSocketURL(
                baseEndpoint: endpoint,
                model: effectiveModel
            ) else {
                self.lastError = "Invalid realtime endpoint URL: \(endpoint)"
                self.stop()
                return
            }

            let wsConfig = URLSessionConfiguration.ephemeral
            wsConfig.timeoutIntervalForRequest = 60
            wsConfig.timeoutIntervalForResource = 0
            wsConfig.connectionProxyDictionary = [:]
            let session = URLSession(configuration: wsConfig)
            let task = session.webSocketTask(with: wsURL)
            task.maximumMessageSize = 8 * 1024 * 1024
            self.urlSession = session
            self.wsTask = task
            self.status = "Connecting (\(effectiveModel))…"
            task.resume()

            let modeDesc = self.isVoiceReplyEnabled ? "voice+visual" : "text+autonomous Mac control"
            self.appendLog(.system, "Sky Live connected to \(effectiveModel) (\(screenW)×\(screenH), \(modeDesc))")
            self.overlay.show()
            self.humanGuard.start { [weak self] reason in
                self?.triggerHumanInterrupt(reason: reason)
            }

            self.receiveTask = Task { [weak self] in
                await self?.runReceiveLoop()
            }

            do {
                let msg = try SkyRealtimeWire.encodeSessionUpdate(
                    screenWidth: screenW,
                    screenHeight: screenH,
                    maxSteps: 12,
                    audioOutputVoice: self.isVoiceReplyEnabled ? self.voiceName : nil
                )
                try await self.sendText(msg)
                self.status = "Watching screen · Ready"
                self.startScreenWatcher()
                if enableMic {
                    self.setMicEnabled(true)
                }
            } catch {
                self.lastError = error.localizedDescription
                self.stop()
            }
        }
    }

    func stop() {
        permissionPollTask?.cancel()
        permissionPollTask = nil
        screenCapture.stop()
        stopMicrophone()
        audioPlayer.stop()
        activeAudioResponseID = ""
        executor.abortCurrentBatch()
        humanGuard.stop()
        overlay.hide()
        receiveTask?.cancel()
        receiveTask = nil
        wsTask?.cancel(with: .normalClosure, reason: nil)
        wsTask = nil
        urlSession?.invalidateAndCancel()
        urlSession = nil
        isActive = false
        isMicEnabled = false
        isExecutingActions = false
        pendingGuardian = nil
        activeAssistantLogID = nil
        activeAssistantResponseID = nil
        assistantBubbleByResponseID.removeAll()
        cancelledResponseIDs.removeAll()
        currentVoicePartialID = nil
        latestPreviewImage = nil
        status = "Idle"
    }

    func setVoiceReplyEnabled(_ enabled: Bool) {
        isVoiceReplyEnabled = enabled
        if !enabled {
            audioPlayer.stop()
            activeAudioResponseID = ""
        }
        guard isActive else { return }
        Task { [weak self] in
            guard let self else { return }
            if let msg = try? SkyRealtimeWire.encodeSessionUpdate(
                screenWidth: self.activeScreenW,
                screenHeight: self.activeScreenH,
                audioOutputVoice: enabled ? self.voiceName : nil
            ) {
                try? await self.sendText(msg)
            }
        }
    }

    func sendTypedPrompt() {
        let trimmed = draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, isActive else { return }
        draftPrompt = ""
        appendLog(.user, trimmed)
        activeAssistantLogID = nil
        Task { [weak self] in
            guard let self else { return }
            // Capture one fresh frame right before sending the prompt so visual
            // memory includes the latest screen state immediately!
            if self.hasScreenPermission,
               let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false) {
                self.sendScreenFrame(fresh)
            }
            do {
                let payload = try SkyRealtimeWire.encodeJSON([
                    "type": "input_text",
                    "text": trimmed,
                ])
                try await self.sendText(payload)
                self.status = "Thinking…"
            } catch {
                self.lastError = error.localizedDescription
            }
        }
    }

    func respondToGuardian(allow: Bool) {
        guard let pending = pendingGuardian else { return }
        pendingGuardian = nil
        appendLog(.guardian, allow ? "Approved: \(pending.reason)" : "Denied: \(pending.reason)")
        Task { [weak self] in
            guard let self else { return }
            do {
                let payload = try SkyRealtimeWire.encodeJSON([
                    "type": "computer.safety.decision",
                    "check_id": pending.id,
                    "decision": allow ? "allow" : "deny",
                ])
                try await self.sendText(payload)
            } catch {
                self.lastError = error.localizedDescription
            }
        }
    }

    func triggerHumanInterrupt(reason: String) {
        guard isActive else { return }
        audioPlayer.stop()
        activeAudioResponseID = ""
        executor.abortCurrentBatch()
        humanGuard.setAgentExecuting(false)
        isExecutingActions = false
        pendingGuardian = nil
        status = "Paused (\(reason))"
        appendLog(.system, "Interrupted by user (\(reason)) — you have full control.")
        Task { [weak self] in
            guard let self else { return }
            if let payload = try? SkyRealtimeWire.encodeJSON([
                "type": "computer.interrupt",
                "reason": reason,
            ]) {
                try? await self.sendText(payload)
            }
        }
    }

    func setMicEnabled(_ enabled: Bool) {
        if !enabled {
            stopMicrophone()
            isMicEnabled = false
            return
        }
        guard isActive else { return }
        startMicrophone()
    }

    private func sendScreenFrame(_ frame: SkyScreenFrame) {
        guard isActive else { return }
        if let img = NSImage(data: frame.jpegData) {
            self.latestPreviewImage = img
        }
        Task { [weak self] in
            guard let self else { return }
            if let json = try? SkyRealtimeWire.encodeScreenFrame(frame) {
                try? await self.sendText(json)
            }
        }
    }

    private func sendText(_ text: String) async throws {
        guard let wsTask else { return }
        try await wsTask.send(.string(text))
    }

    private func runReceiveLoop() async {
        while !Task.isCancelled, let wsTask {
            do {
                let message = try await wsTask.receive()
                switch message {
                case .string(let text):
                    handleServerJSON(text)
                case .data(let data):
                    handleServerJSON(String(decoding: data, as: UTF8.self))
                @unknown default:
                    break
                }
            } catch {
                if !Task.isCancelled && isActive {
                    lastError = "Sky connection closed: \(error.localizedDescription)"
                    status = "Disconnected"
                    isActive = false
                }
                break
            }
        }
    }

    private func handleServerJSON(_ text: String) {
        guard let data = text.data(using: .utf8),
              let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let type = root["type"] as? String else {
            return
        }

        switch type {
        case "transcription_session.updated":
            status = "Live · Watching screen"

        case "screen.memory.updated":
            memoryHUD.framesIngested = (root["frames_ingested"] as? NSNumber)?.intValue ?? memoryHUD.framesIngested
            memoryHUD.curTokens = (root["cur_tokens"] as? NSNumber)?.intValue ?? memoryHUD.curTokens
            memoryHUD.budgetTokens = (root["budget_tokens"] as? NSNumber)?.intValue ?? memoryHUD.budgetTokens
            memoryHUD.compactions = (root["compactions"] as? NSNumber)?.intValue ?? memoryHUD.compactions
            memoryHUD.evictedTokens = (root["evicted_tokens"] as? NSNumber)?.intValue ?? memoryHUD.evictedTokens
            memoryHUD.overBaseMax = (root["over_base_max"] as? NSNumber)?.intValue ?? memoryHUD.overBaseMax
            memoryHUD.lastVisionMs = (root["last_vision_ms"] as? NSNumber)?.doubleValue ?? memoryHUD.lastVisionMs
            memoryHUD.lastCompactMs = (root["last_compact_ms"] as? NSNumber)?.doubleValue ?? memoryHUD.lastCompactMs

        case "transcription.segment":
            let segText = (root["text"] as? String) ?? ""
            let isFinal = (root["is_final"] as? Bool) ?? false
            if !segText.isEmpty {
                if let id = currentVoicePartialID,
                   let idx = logs.firstIndex(where: { $0.id == id }) {
                    logs[idx].text = isFinal ? segText : "\(segText)…"
                } else {
                    let entry = SkyLogEntry(role: .user, text: isFinal ? segText : "\(segText)…")
                    currentVoicePartialID = entry.id
                    logs.append(entry)
                }
                if isFinal {
                    currentVoicePartialID = nil
                    activeAssistantLogID = nil
                    status = "Thinking…"
                }
                syncOverlay()
            }

        case "response.text.delta":
            let delta = (root["text"] as? String) ?? ""
            guard !delta.isEmpty else { return }
            let respID = (root["response_id"] as? String) ?? ""
            if !respID.isEmpty && cancelledResponseIDs.contains(respID) {
                return
            }
            if !respID.isEmpty,
               let bubbleID = assistantBubbleByResponseID[respID],
               let idx = logs.firstIndex(where: { $0.id == bubbleID }) {
                logs[idx].text += delta
            } else if respID.isEmpty,
                      let id = activeAssistantLogID,
                      let idx = logs.firstIndex(where: { $0.id == id }) {
                logs[idx].text += delta
            } else {
                let entry = SkyLogEntry(role: .assistant, text: delta)
                activeAssistantLogID = entry.id
                activeAssistantResponseID = respID.isEmpty ? nil : respID
                if !respID.isEmpty {
                    assistantBubbleByResponseID[respID] = entry.id
                    if assistantBubbleByResponseID.count > 64 {
                        assistantBubbleByResponseID.removeAll()
                        assistantBubbleByResponseID[respID] = entry.id
                    }
                }
                logs.append(entry)
            }
            syncOverlay()

        case "response.completed":
            let respID = (root["response_id"] as? String) ?? ""
            if respID.isEmpty || respID == activeAssistantResponseID {
                activeAssistantLogID = nil
                activeAssistantResponseID = nil
            }
            if !isExecutingActions && pendingGuardian == nil {
                status = "Live · Watching screen"
            }
            syncOverlay()

        case "computer.safety.started":
            let checkID = (root["check_id"] as? String) ?? UUID().uuidString
            let respID = (root["response_id"] as? String) ?? ""
            let reason = (root["reason"] as? String) ?? "High-risk action requires approval"
            let rawCmds = (root["commands"] as? [[String: Any]]) ?? []
            let parsed = rawCmds.compactMap { SkyParsedCommand.parse(from: $0) }
            pendingGuardian = SkyPendingGuardian(
                id: checkID,
                responseID: respID,
                reason: reason,
                commands: parsed
            )
            status = "Waiting for Guardian approval"
            appendLog(.guardian, "Approval required: \(reason)")
            NSApp.activate(ignoringOtherApps: false)

        case "computer.safety.finished":
            let outcome = (root["outcome"] as? String) ?? ""
            if outcome != "allowed" {
                pendingGuardian = nil
                status = "Action \(outcome)"
            }

        case "computer.commands":
            let batchID = (root["batch_id"] as? String) ?? ""
            let rawCmds = (root["commands"] as? [[String: Any]]) ?? []
            let parsed = rawCmds.compactMap { SkyParsedCommand.parse(from: $0) }
            guard !parsed.isEmpty else { return }
            let summary = parsed.map(\.raw).joined(separator: " → ")
            appendLog(.action, summary)
            runCommandBatch(batchID: batchID, commands: parsed)

        case "input_audio_buffer.speech_started":
            audioPlayer.stop()
            activeAudioResponseID = ""
            status = "Listening…"

        case "audio.delta":
            guard isVoiceReplyEnabled,
                  let b64 = root["audio"] as? String,
                  let pcm = Data(base64Encoded: b64) else { return }
            let respID = (root["response_id"] as? String) ?? ""
            let rate = (root["sample_rate"] as? NSNumber)?.intValue ?? 24000
            let ch = (root["channels"] as? NSNumber)?.intValue ?? 1
            let textCursor = (root["text_cursor"] as? NSNumber)?.intValue
            if respID != activeAudioResponseID {
                activeAudioResponseID = respID
                audioPlayer.beginStream()
            }
            status = "Speaking…"
            let chunk = AudioStreamChunk(pcm16: pcm, sampleRate: rate, channels: ch)
            audioPlayer.enqueue(chunk) { [weak self] in
                guard let self, let cursor = textCursor, !respID.isEmpty,
                      self.activeAudioResponseID == respID else { return }
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if let ack = try? SkyRealtimeWire.encodeJSON([
                        "type": "response.playback_ack",
                        "response_id": respID,
                        "text_cursor": cursor,
                    ]) {
                        try? await self.sendText(ack)
                    }
                }
            }

        case "audio.done":
            let respID = (root["response_id"] as? String) ?? ""
            let finalCursor = (root["text_cursor"] as? NSNumber)?.intValue
            audioPlayer.finishStream()
            if let cursor = finalCursor, !respID.isEmpty {
                Task { [weak self] in
                    guard let self else { return }
                    if let ack = try? SkyRealtimeWire.encodeJSON([
                        "type": "response.playback_ack",
                        "response_id": respID,
                        "text_cursor": cursor,
                        "final": true,
                    ]) {
                        try? await self.sendText(ack)
                    }
                }
            }

        case "response.cancelled":
            let respID = (root["response_id"] as? String) ?? ""
            if !respID.isEmpty {
                cancelledResponseIDs.insert(respID)
                if cancelledResponseIDs.count > 64 {
                    cancelledResponseIDs.removeAll()
                    cancelledResponseIDs.insert(respID)
                }
            }
            audioPlayer.stop()
            activeAudioResponseID = ""
            activeAssistantLogID = nil
            activeAssistantResponseID = nil
            status = "Interrupted · Listening"
            syncOverlay()

        case "computer.interrupted":
            audioPlayer.stop()
            activeAudioResponseID = ""
            executor.abortCurrentBatch()
            isExecutingActions = false
            humanGuard.setAgentExecuting(false)
            pendingGuardian = nil
            status = "Live · Interrupted"

        case "error", "response.failed":
            let msg = (root["error"] as? String) ?? (root["message"] as? String) ?? "Unknown server error"
            lastError = msg
            status = "Error"

        default:
            break
        }
    }

    private func runCommandBatch(batchID: String, commands: [SkyParsedCommand]) {
        isExecutingActions = true
        humanGuard.setAgentExecuting(true)
        status = "Executing (\(commands.count) action\(commands.count == 1 ? "" : "s"))…"

        Task { [weak self] in
            guard let self else { return }
            let outcome = await self.executor.executeBatch(commands, overlay: self.overlay)
            self.humanGuard.setAgentExecuting(false)
            self.isExecutingActions = false

            for r in outcome.results {
                if let out = r.output, !out.isEmpty, r.kind != "done" {
                    let preview = String(out.prefix(240))
                    self.appendLog(.action, "[\(r.kind) ✓] \(preview)")
                } else if let err = r.error, !err.isEmpty {
                    self.appendLog(.action, "[\(r.kind) ✗] \(err)")
                }
            }

            if outcome.aborted {
                self.status = "Paused (user control)"
                return
            }

            // Allow browser/app launches enough time to render before capturing the
            // updated screen for the next autonomous computer-use step.
            let launchedAppOrURL = commands.contains { $0.kind == "open_url" || $0.kind == "open_app" }
            let settleNs: UInt64 = launchedAppOrURL ? 1_100_000_000 : 280_000_000
            try? await Task.sleep(nanoseconds: settleNs)
            let postFrame = self.hasScreenPermission
                ? (try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false))
                : nil

            var payload: [String: Any] = [
                "type": "computer.command.results",
                "batch_id": batchID,
                "aborted": outcome.aborted,
                "has_done": outcome.hasDone,
                "results": outcome.results.map { r -> [String: Any] in
                    var d: [String: Any] = ["index": r.index, "kind": r.kind, "ok": r.ok]
                    if let out = r.output, !out.isEmpty { d["output"] = out }
                    if let err = r.error { d["error"] = err }
                    return d
                },
            ]
            if let f = postFrame {
                payload["image"] = "data:image/jpeg;base64," + f.jpegData.base64EncodedString()
                payload["width"] = f.logicalWidth
                payload["height"] = f.logicalHeight
                payload["cursor_x"] = f.cursorX
                payload["cursor_y"] = f.cursorY
                payload["front_app"] = f.frontApp
                payload["window_title"] = f.windowTitle
                payload["focused_role"] = f.focusedRole
                if !f.axElements.isEmpty {
                    payload["ax_elements"] = f.axElements
                }
                payload["secure_input"] = f.secureInput
                payload["frame_seq"] = f.frameSeq
            }
            if let json = try? SkyRealtimeWire.encodeJSON(payload) {
                try? await self.sendText(json)
            }
            self.status = outcome.hasDone ? "Live · Done" : "Live · Observing result…"
        }
    }

    private func syncOverlay() {
        guard isActive else { return }
        overlay.updateBubbles(logs, status: status, isExecuting: isExecutingActions)
    }

    private func appendLog(_ role: SkyLogEntry.Role, _ text: String) {
        logs.append(SkyLogEntry(role: role, text: text))
        if logs.count > 120 {
            logs.removeFirst(logs.count - 120)
        }
        syncOverlay()
    }

    // Continuous 16 kHz mono PCM16 mic tap -> `input_audio_buffer.append` for
    // real-time "边说边做" alongside screen watching (zero TTS output!).
    private func startMicrophone() {
        stopMicrophone()
        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0 else {
            lastError = "No active microphone input device."
            return
        }
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 16_000,
            channels: 1,
            interleaved: true
        ), let converter = AVAudioConverter(from: hwFormat, to: targetFormat) else {
            lastError = "Failed to configure 16 kHz PCM16 microphone converter."
            return
        }

        SkyMicTapInstaller.install(
            on: inputNode,
            hwFormat: hwFormat,
            targetFormat: targetFormat,
            converter: converter
        ) { [weak self] pcmData in
            Task { @MainActor [weak self] in
                guard let self, self.isActive, self.isMicEnabled else { return }
                if let msg = try? SkyRealtimeWire.encodeJSON([
                    "type": "input_audio_buffer.append",
                    "audio": pcmData.base64EncodedString(),
                ]) {
                    try? await self.sendText(msg)
                }
            }
        }

        do {
            try engine.start()
            self.audioEngine = engine
            self.isMicEnabled = true
        } catch {
            inputNode.removeTap(onBus: 0)
            lastError = "Microphone start failed: \(error.localizedDescription)"
        }
    }

    private func stopMicrophone() {
        if let engine = audioEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            audioEngine = nil
        }
    }
}

/// Non-isolated CoreAudio tap installer so Swift 6 never injects a `@MainActor`
/// executor assertion (`_swift_task_checkIsolatedSwift`) on the realtime audio thread.
private enum SkyMicTapInstaller {
    private final class TapState: @unchecked Sendable {
        let converter: AVAudioConverter
        let targetFormat: AVAudioFormat
        var pending = Data()
        let onPCM16: @Sendable (Data) -> Void
        static let chunkBytes = 3_200  // exact 100 ms at 16 kHz mono PCM16

        init(
            converter: AVAudioConverter,
            targetFormat: AVAudioFormat,
            onPCM16: @escaping @Sendable (Data) -> Void
        ) {
            self.converter = converter
            self.targetFormat = targetFormat
            self.onPCM16 = onPCM16
        }

        private final class OnceBox: @unchecked Sendable {
            var buf: AVAudioPCMBuffer?
            init(_ b: AVAudioPCMBuffer) { self.buf = b }
            func take() -> AVAudioPCMBuffer? {
                let v = buf
                buf = nil
                return v
            }
        }

        func process(_ buffer: AVAudioPCMBuffer) {
            let ratio = targetFormat.sampleRate / max(1.0, buffer.format.sampleRate)
            let capacity = max(AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64, 512)
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else {
                return
            }
            var error: NSError?
            let box = OnceBox(buffer)
            let status = converter.convert(to: outBuf, error: &error) { _, outStatus in
                guard let next = box.take() else {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                outStatus.pointee = .haveData
                return next
            }
            guard status != .error, error == nil, outBuf.frameLength > 0,
                  let ch = outBuf.int16ChannelData else {
                return
            }
            let byteCount = Int(outBuf.frameLength) * MemoryLayout<Int16>.size
            pending.append(UnsafeBufferPointer(
                start: UnsafeRawPointer(ch[0]).assumingMemoryBound(to: UInt8.self),
                count: byteCount
            ))
            while pending.count >= Self.chunkBytes {
                let slice = Data(pending.prefix(Self.chunkBytes))
                pending.removeFirst(Self.chunkBytes)
                onPCM16(slice)
            }
        }
    }

    static func install(
        on inputNode: AVAudioInputNode,
        hwFormat: AVAudioFormat,
        targetFormat: AVAudioFormat,
        converter: AVAudioConverter,
        onPCM16: @escaping @Sendable (Data) -> Void
    ) {
        let state = TapState(converter: converter, targetFormat: targetFormat, onPCM16: onPCM16)
        inputNode.installTap(onBus: 0, bufferSize: 2048, format: hwFormat) { buffer, _ in
            state.process(buffer)
        }
    }
}

/// Compact floating Sky Live panel embedded in `RootView` when Sky Live is active.
struct SkyLivePanelView: View {
    @ObservedObject var sky: SkyLiveController

    var body: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                Circle()
                    .fill(sky.isExecutingActions ? Color.orange : Color.cyan)
                    .frame(width: 8, height: 8)
                Text("Sky Live · \(sky.status)")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                Text(sky.memoryHUD.compactSummary)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.primary.opacity(0.06))
                    .clipShape(Capsule())
                Button {
                    sky.setVoiceReplyEnabled(!sky.isVoiceReplyEnabled)
                } label: {
                    Label(sky.isVoiceReplyEnabled ? "Voice On" : "Text Only",
                          systemImage: sky.isVoiceReplyEnabled ? "speaker.wave.2.fill" : "text.bubble")
                        .font(.system(size: 11, weight: .medium))
                }
                .buttonStyle(.bordered)
                .tint(sky.isVoiceReplyEnabled ? .mint : .secondary)
                .controlSize(.small)
                Button {
                    sky.setMicEnabled(!sky.isMicEnabled)
                } label: {
                    Label(sky.isMicEnabled ? "Mic On" : "Mic Off",
                          systemImage: sky.isMicEnabled ? "mic.fill" : "mic.slash")
                        .font(.system(size: 11, weight: .medium))
                }
                .buttonStyle(.bordered)
                .tint(sky.isMicEnabled ? .cyan : .secondary)
                .controlSize(.small)
                Button("Stop (2×Esc)") {
                    sky.triggerHumanInterrupt(reason: "stop_button")
                }
                .buttonStyle(.bordered)
                .tint(.red)
                .controlSize(.small)
            }

            if !sky.hasScreenPermission || !sky.hasAccessibilityPermission {
                HStack(spacing: 10) {
                    Image(systemName: "lock.shield.fill")
                        .foregroundStyle(.orange)
                    Text("macOS 操控权限未就绪：")
                        .font(.system(size: 11, weight: .semibold))
                    if !sky.hasScreenPermission {
                        Button("授权录屏（实时看屏）") {
                            sky.requestScreenPermission()
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .controlSize(.small)
                    } else {
                        Label("录屏已授权", systemImage: "checkmark.circle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(.green)
                    }
                    if !sky.hasAccessibilityPermission {
                        Button("授权辅助功能（自动键鼠操作）") {
                            sky.requestAccessibilityPermission()
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .controlSize(.small)
                    } else {
                        Label("键鼠操控已授权", systemImage: "checkmark.circle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(.green)
                    }
                    Button("勾选后点此重启生效") {
                        sky.relaunchApp(endpoint: sky.currentEndpoint)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    Spacer()
                }
                .padding(8)
                .background(Color.orange.opacity(0.14))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.orange.opacity(0.5), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            if let guardian = sky.pendingGuardian {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Image(systemName: "shield.lefthalf.filled.badge.checkmark")
                            .foregroundStyle(.orange)
                        Text("Guardian Safety Check")
                            .font(.system(size: 12, weight: .bold))
                        Spacer()
                    }
                    Text(guardian.reason)
                        .font(.system(size: 12))
                    Text(guardian.commands.map(\.raw).joined(separator: "\n"))
                        .font(.system(size: 11, design: .monospaced))
                        .padding(6)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.black.opacity(0.08))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                    HStack {
                        Button("Allow Action") {
                            sky.respondToGuardian(allow: true)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .controlSize(.small)
                        Button("Deny") {
                            sky.respondToGuardian(allow: false)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
                .padding(10)
                .background(Color.orange.opacity(0.12))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.orange.opacity(0.55), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            if let err = sky.lastError {
                Text(err)
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            HStack(alignment: .top, spacing: 8) {
                if let preview = sky.latestPreviewImage {
                    Image(nsImage: preview)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(width: 150, height: 94)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6)
                                .stroke(Color.cyan.opacity(0.35), lineWidth: 1)
                        )
                }
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 6) {
                            ForEach(sky.logs) { item in
                                SkyLogRowView(item: item, roleColor: color(for: item.role))
                                    .id(item.id)
                            }
                            Color.clear
                                .frame(height: 1)
                                .id("sky-log-bottom")
                        }
                        .padding(6)
                    }
                    .frame(minHeight: 200, maxHeight: 340)
                    .background(Color.primary.opacity(0.03))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .onChange(of: sky.logs.count) { _, _ in
                        withAnimation(.easeOut(duration: 0.12)) {
                            proxy.scrollTo("sky-log-bottom", anchor: .bottom)
                        }
                    }
                    .onChange(of: sky.logs.last?.text ?? "") { _, _ in
                        proxy.scrollTo("sky-log-bottom", anchor: .bottom)
                    }
                }
            }

            HStack(spacing: 8) {
                TextField("边说边做：直接说话，或输入指令让 Sky 操作电脑…", text: $sky.draftPrompt)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { sky.sendTypedPrompt() }
                Button("Send") {
                    sky.sendTypedPrompt()
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .controlSize(.small)
                .disabled(sky.draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(10)
        .background(Color.cyan.opacity(0.06))
        .overlay(
            Rectangle()
                .frame(height: 1)
                .foregroundStyle(Color.cyan.opacity(0.25)),
            alignment: .bottom
        )
    }

    private func color(for role: SkyLogEntry.Role) -> Color {
        switch role {
        case .user: return .primary
        case .assistant: return .cyan
        case .action: return .purple
        case .guardian: return .orange
        case .system: return .secondary
        }
    }
}

private struct SkyLogRowView: View {
    let item: SkyLogEntry
    let roleColor: Color

    var body: some View {
        let isAction = item.role == .action
        let label = isAction ? "TOOL" : item.role.rawValue.uppercased()
        let textFont: Font = isAction
            ? .system(size: 12, design: .monospaced)
            : .system(size: 12)
        HStack(alignment: .top, spacing: 6) {
            Text(label)
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(roleColor)
                .frame(width: 68, alignment: .leading)
            Text(item.text)
                .font(textFont)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(isAction ? 6 : 2)
        .background(isAction ? Color.purple.opacity(0.10) : Color.clear)
        .overlay(
            RoundedRectangle(cornerRadius: 6)
                .stroke(isAction ? Color.purple.opacity(0.35) : Color.clear, lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }
}
