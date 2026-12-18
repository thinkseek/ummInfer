// SPDX-License-Identifier: Apache-2.0
// Real-time Sky Computer-Use session controller for ummmlx:
// - Streams live macOS screen frames into Inkling-2-Mini PR #1 `visual_shared` KV
// - Supports simultaneous continuous voice (16 kHz PCM16 -> /v1/realtime) & typed text
// - Text-only responses (`audio_output: null`, zero TTS latency!)
// - Executes typed `computer.commands` via CGEvent + virtual cursor/Ink overlay
// - Enforces Guardian safety approval cards & human-priority physical interrupt

@preconcurrency import AVFoundation
@preconcurrency import AudioToolbox
import AppKit
import CoreAudio
import CoreMedia
import Foundation
import SwiftUI

struct SkyAudioInputDevice: Identifiable, Equatable, Sendable {
    let uid: String
    let name: String
    let isVirtual: Bool
    var id: String { uid }
}

enum SkyAudioInputDevices {
    static func list() -> [SkyAudioInputDevice] {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.microphone, .external],
            mediaType: .audio,
            position: .unspecified
        )
        return discovery.devices.map { dev in
            let isVirt = dev.localizedName.localizedCaseInsensitiveContains("BlackHole") ||
                         dev.modelID.localizedCaseInsensitiveContains("Virtual")
            return SkyAudioInputDevice(uid: dev.uniqueID, name: dev.localizedName, isVirtual: isVirt)
        }
    }

    static func resolveDevice(uid: String) -> AVCaptureDevice? {
        if !uid.isEmpty, let exact = AVCaptureDevice(uniqueID: uid) {
            return exact
        }
        return AVCaptureDevice.default(for: .audio)
    }
}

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
    var liveFramesInjected: Int = 0
    var curTokens: Int = 0
    var budgetTokens: Int = 16_384
    var compactions: Int = 0
    var evictedTokens: Int = 0
    var overBaseMax: Int = 0
    var lastVisionMs: Double = 0
    var lastCompactMs: Double = 0

    var compactSummary: String {
        let budgetStr = budgetTokens >= 1_000_000 ? "1M"
            : (budgetTokens == 16_384 ? "16K"
               : (budgetTokens == 8_192 ? "8K" : "\(budgetTokens)"))
        let inj = liveFramesInjected > 0 ? " · live+\(liveFramesInjected)" : ""
        return "visual_shared: \(framesIngested)f\(inj) · \(curTokens)/\(budgetStr) tok · \(compactions) cmp · over=\(overBaseMax)"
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

    static func encodeSpeakerEnroll(
        pcm16Data: Data?,
        threshold: Double = 0.50
    ) throws -> String {
        if let pcm = pcm16Data, !pcm.isEmpty {
            return try encodeJSON([
                "type": "input_audio_buffer.enroll_speaker",
                "audio": pcm.base64EncodedString(),
                "threshold": threshold,
            ])
        }
        return try encodeJSON([
            "type": "input_audio_buffer.enroll_speaker",
            "audio": NSNull(),
        ])
    }

    static func encodeSessionUpdate(
        screenWidth: Int,
        screenHeight: Int,
        visualBudgetTokens: Int = 16_384,
        maxSteps: Int = 1000,
        silenceMs: Int = 450,
        audioOutputVoice: String? = nil,
        history: [[String: String]] = [],
        reasoningEffort: String = "none"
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
        var cu: [String: Any] = [
            "enabled": true,
            "visual_budget_tokens": visualBudgetTokens,
            "max_steps": maxSteps,
            "screen_width": screenWidth,
            "screen_height": screenHeight,
            "reasoning_effort": reasoningEffort,
        ]
        if !history.isEmpty {
            cu["history"] = history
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
                "max_new_tokens": 1024,
                "computer_use": cu,
            ],
        ])
    }

    static func extractServerErrorMessage(from root: [String: Any]) -> String {
        if let errStr = root["error"] as? String, !errStr.isEmpty {
            return errStr
        }
        if let errObj = root["error"] as? [String: Any],
           let nested = errObj["message"] as? String, !nested.isEmpty {
            return nested
        }
        if let msg = root["message"] as? String, !msg.isEmpty {
            return msg
        }
        return "Unknown server error"
    }

    static func shrinkJPEGIfNeeded(_ data: Data, maxBytes: Int = 600_000) -> Data {
        guard data.count > maxBytes,
              let img = NSImage(data: data),
              let tiff = img.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff) else {
            return data
        }
        for q in [0.55, 0.38, 0.25] as [CGFloat] {
            if let smaller = rep.representation(using: .jpeg, properties: [.compressionFactor: q]),
               smaller.count <= maxBytes {
                return smaller
            }
        }
        return data
    }

    static func encodeScreenFrame(_ frame: SkyScreenFrame, passive: Bool = false) throws -> String {
        let safeJPEG = shrinkJPEGIfNeeded(frame.jpegData)
        let dataURL = "data:image/jpeg;base64," + safeJPEG.base64EncodedString()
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
        if passive {
            obj["passive"] = true
        }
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
    @Published var voiceprintEnrolled: Bool = false
    @Published var isEnrollingVoiceprint: Bool = false
    @Published var voiceprintProgress: Double = 0.0
    @Published var voiceprintBackend: String = "CAM++"
    @Published var bystanderBlockedCount: Int = 0
    @Published var micLevel: Double = 0.0
    @Published var availableMics: [SkyAudioInputDevice] = []
    @Published var selectedMicUID: String = UserDefaults.standard.string(forKey: "sky.captureMicUID") ?? ""
    @Published var lastVoiceprintTranscript: String = ""
    @Published var maxStepsLimit: Int = {
        let saved = UserDefaults.standard.integer(forKey: "sky.maxStepsLimit")
        return saved >= 20 ? min(saved, 5000) : 1000
    }()
    @Published var autoResumeLongTasks: Bool = {
        if UserDefaults.standard.object(forKey: "sky.autoResumeLongTasks") == nil {
            return true
        }
        return UserDefaults.standard.bool(forKey: "sky.autoResumeLongTasks")
    }()
    /// Default `"none"` gives ultra-fast (~0.2-0.5s) desktop control with zero
    /// mid-thought thinking-cap truncation; switchable in toolbar to `"low"` / `"medium"`.
    @Published var reasoningEffort: String = {
        let saved = UserDefaults.standard.string(forKey: "sky.reasoningEffort") ?? ""
        return ["none", "low", "medium"].contains(saved) ? saved : "none"
    }()

    struct PersistedTurn: Codable, Equatable {
        let role: String
        let content: String
    }

    struct ActiveTaskCheckpoint: Codable, Equatable {
        var goal: String
        var totalSteps: Int
        var active: Bool
    }

    private var persistedTurns: [PersistedTurn] = []
    private var activeCheckpoint: ActiveTaskCheckpoint?
    private var pendingAutoResumeAfterReconnect: Bool = false
    private var reconnectAttempts: Int = 0
    private var lastModelRequested: String = "deepseek-v41-native"
    private var lastMicEnabledRequested: Bool = true
    private static let historyStorageURL: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        let dir = base.appendingPathComponent("ummmlx", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("sky_history.json")
    }()
    private static let checkpointStorageURL: URL = {
        historyStorageURL.deletingLastPathComponent().appendingPathComponent("sky_checkpoint.json")
    }()

    init() {
        loadPersistedHistory()
        if let data = try? Data(contentsOf: Self.checkpointStorageURL),
           let ck = try? JSONDecoder().decode(ActiveTaskCheckpoint.self, from: data),
           ck.active, !ck.goal.isEmpty {
            activeCheckpoint = ck
        }
    }

    private func saveCheckpoint(_ ck: ActiveTaskCheckpoint?) {
        activeCheckpoint = ck
        if let ck, ck.active, !ck.goal.isEmpty {
            if let encoded = try? JSONEncoder().encode(ck) {
                try? encoded.write(to: Self.checkpointStorageURL, options: .atomic)
            }
        } else {
            try? FileManager.default.removeItem(at: Self.checkpointStorageURL)
        }
    }

    func setAutoResumeLongTasks(_ enabled: Bool) {
        autoResumeLongTasks = enabled
        UserDefaults.standard.set(enabled, forKey: "sky.autoResumeLongTasks")
        appendLog(.system, enabled ? "已开启满步/断连自动续跑" : "已关闭自动续跑（达步数上限将暂停）")
    }

    func setReasoningEffort(_ effort: String) {
        let clean = ["none", "low", "medium"].contains(effort) ? effort : "none"
        reasoningEffort = clean
        UserDefaults.standard.set(clean, forKey: "sky.reasoningEffort")
        let label = clean == "none" ? "极速直出 (none)" : (clean == "low" ? "轻量思考 (low)" : "深度思考 (medium)")
        appendLog(.system, "推理模式已切换为：\(label)")
        guard isActive else { return }
        Task { [weak self] in
            guard let self else { return }
            if let msg = try? SkyRealtimeWire.encodeSessionUpdate(
                screenWidth: self.activeScreenW,
                screenHeight: self.activeScreenH,
                maxSteps: self.maxStepsLimit,
                audioOutputVoice: self.isVoiceReplyEnabled ? self.voiceName : nil,
                reasoningEffort: self.reasoningEffort
            ) {
                try? await self.sendText(msg)
            }
        }
    }

    /// Formats command batches concisely for chat & floating screen overlay so
    /// 130-segment Fourier/freehand drawings render cleanly instead of a 4 KB drag wall.
    nonisolated static func compactCommandSummary(_ commands: [SkyParsedCommand]) -> String {
        var parts: [String] = []
        var i = 0
        var totalDrags = 0
        var strokeGroups = 0
        while i < commands.count {
            if commands[i].kind == "drag" {
                var j = i
                while j < commands.count && commands[j].kind == "drag" {
                    j += 1
                }
                let segs = j - i
                totalDrags += segs
                strokeGroups += 1
                if segs == 1 {
                    parts.append(commands[i].raw)
                } else {
                    parts.append("✏️ 连续绘制(\(segs)段)")
                }
                i = j
            } else if commands[i].kind == "press" && commands[i].key == "7" &&
                        i + 1 < commands.count && commands[i + 1].kind == "drag" {
                i += 1
            } else {
                parts.append(commands[i].raw)
                i += 1
            }
        }
        if strokeGroups >= 3 && totalDrags >= 12 {
            let nonDraw = parts.filter { !$0.hasPrefix("✏️") }
            var compact = Array(nonDraw.prefix(4))
            compact.append("✏️ 绘制 \(strokeGroups) 条曲线（共 \(totalDrags) 段）")
            return compact.joined(separator: " → ")
        }
        if parts.count > 8 {
            return parts.prefix(7).joined(separator: " → ") + " → …(共\(commands.count)步)"
        }
        return parts.joined(separator: " → ")
    }

    private func loadPersistedHistory() {
        guard let data = try? Data(contentsOf: Self.historyStorageURL),
              let decoded = try? JSONDecoder().decode([PersistedTurn].self, from: data),
              !decoded.isEmpty else {
            return
        }
        persistedTurns = Array(decoded.suffix(48))
        if logs.isEmpty {
            for t in persistedTurns.suffix(24) {
                let role: SkyLogEntry.Role = (t.role == "user") ? .user : .assistant
                logs.append(SkyLogEntry(role: role, text: t.content))
            }
        }
    }

    private func savePersistedTurn(role: String, content: String) {
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, (role == "user" || role == "assistant") else { return }
        let clipped = String(trimmed.prefix(1200))
        if let last = persistedTurns.last, last.role == role && last.content == clipped {
            return
        }
        persistedTurns.append(PersistedTurn(role: role, content: clipped))
        if persistedTurns.count > 48 {
            persistedTurns.removeFirst(persistedTurns.count - 48)
        }
        if let encoded = try? JSONEncoder().encode(persistedTurns) {
            try? encoded.write(to: Self.historyStorageURL, options: .atomic)
        }
    }

    private func persistedHistoryWirePayload() -> [[String: String]] {
        persistedTurns.suffix(24).map { ["role": $0.role, "content": $0.content] }
    }

    func setMaxStepsLimit(_ steps: Int) {
        let clamped = max(20, min(steps, 5000))
        maxStepsLimit = clamped
        UserDefaults.standard.set(clamped, forKey: "sky.maxStepsLimit")
        appendLog(.system, "连续执行上限已切换为 \(clamped) 步")
        guard isActive else { return }
        Task { [weak self] in
            guard let self else { return }
            if let msg = try? SkyRealtimeWire.encodeSessionUpdate(
                screenWidth: self.activeScreenW,
                screenHeight: self.activeScreenH,
                maxSteps: self.maxStepsLimit,
                audioOutputVoice: self.isVoiceReplyEnabled ? self.voiceName : nil,
                reasoningEffort: self.reasoningEffort
            ) {
                try? await self.sendText(msg)
            }
        }
    }

    func clearHistory() {
        persistedTurns.removeAll()
        try? FileManager.default.removeItem(at: Self.historyStorageURL)
        saveCheckpoint(nil)
        pendingAutoResumeAfterReconnect = false
        logs.removeAll()
        appendLog(.system, "已清空历史记录，开始全新对话")
        if isActive {
            let ep = lastEndpoint
            let mdl = resolvedModelName.isEmpty ? lastModelRequested : resolvedModelName
            let mic = isMicEnabled
            start(endpoint: ep, model: mdl, enableMic: mic)
        }
    }

    static let voiceprintSamplePrompt = "「今天天气很不错，帮我打开浏览器查一下最新消息，谢谢。」"

    var selectedMicName: String {
        if selectedMicUID.isEmpty {
            if let def = AVCaptureDevice.default(for: .audio) {
                return "系统默认 (\(def.localizedName))"
            }
            return "系统默认麦克风"
        }
        return availableMics.first(where: { $0.uid == selectedMicUID })?.name ?? "系统默认麦克风"
    }

    func refreshAudioInputDevices() {
        let devs = SkyAudioInputDevices.list()
        availableMics = devs
        if !selectedMicUID.isEmpty && !devs.contains(where: { $0.uid == selectedMicUID }) {
            selectedMicUID = ""
            UserDefaults.standard.set("", forKey: "sky.captureMicUID")
        }
    }

    func selectMicrophone(uid: String) {
        selectedMicUID = uid
        UserDefaults.standard.set(uid, forKey: "sky.captureMicUID")
        appendLog(.system, "已切换麦克风：\(selectedMicName)")
        if isActive && isMicEnabled {
            startMicrophone()
        }
    }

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
    private var enrollPCMBuffer = Data()
    private static let enrollTargetBytes = 160_000  // 5.0s @ 16 kHz mono PCM16
    private static let voiceprintThreshold = 0.42
    private static let voiceprintStorageURL: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        let dir = base.appendingPathComponent("ummmlx", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("voiceprint_16k.pcm")
    }()

    private var urlSession: URLSession?
    private var wsTask: URLSessionWebSocketTask?
    private var receiveTask: Task<Void, Never>?
    private var micSession: SkyCaptureMicSession?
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
            maxWidth: 1024,
            jpegQuality: 0.78,
            onFrame: { [weak self] frame in
                guard let self else { return }
                // Pause passive background polling while Sky is actively
                // thinking or executing a batch — typed prompts, speech_started,
                // and post-action settle already sync the exact freshest frame.
                if self.isExecutingActions ||
                    self.status == "Thinking…" ||
                    self.status.hasPrefix("Executing") ||
                    self.status == "Live · Observing result…" {
                    return
                }
                self.sendScreenFrame(frame, passive: true)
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
        isReconnect: Bool = false,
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
        self.lastModelRequested = model
        self.lastMicEnabledRequested = enableMic
        if !isReconnect {
            self.reconnectAttempts = 0
        }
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
                let histWire = self.persistedHistoryWirePayload()
                let msg = try SkyRealtimeWire.encodeSessionUpdate(
                    screenWidth: screenW,
                    screenHeight: screenH,
                    maxSteps: self.maxStepsLimit,
                    audioOutputVoice: self.isVoiceReplyEnabled ? self.voiceName : nil,
                    history: histWire,
                    reasoningEffort: self.reasoningEffort
                )
                try await self.sendText(msg)
                if !histWire.isEmpty {
                    self.appendLog(.system, "已恢复最近 \(histWire.count) 条历史对话上下文")
                }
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
        isEnrollingVoiceprint = false
        voiceprintProgress = 0.0
        enrollPCMBuffer.removeAll(keepingCapacity: false)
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
                maxSteps: self.maxStepsLimit,
                audioOutputVoice: enabled ? self.voiceName : nil,
                reasoningEffort: self.reasoningEffort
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
        savePersistedTurn(role: "user", content: trimmed)
        saveCheckpoint(ActiveTaskCheckpoint(goal: trimmed, totalSteps: 0, active: true))
        activeAssistantLogID = nil
        Task { [weak self] in
            guard let self else { return }
            // Capture and synchronously await sending one fresh frame BEFORE
            // sending input_text so the server NEVER races against stale screen KV!
            if self.hasScreenPermission,
               let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false) {
                await self.sendScreenFrameNow(fresh)
            }
            do {
                let payload = try SkyRealtimeWire.encodeJSON([
                    "type": "input_text",
                    "text": trimmed,
                ])
                try await self.sendText(payload)
                self.status = "Thinking…"
            } catch {
                self.lastError = "发送指令失败：\(error.localizedDescription)"
                self.status = "发送失败"
                self.appendLog(.guardian, "❌ 发送指令失败：\(error.localizedDescription)")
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
                self.lastError = "发送指令失败：\(error.localizedDescription)"
                self.status = "发送失败"
                self.appendLog(.guardian, "❌ 发送指令失败：\(error.localizedDescription)")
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
        isEnrollingVoiceprint = false
        voiceprintProgress = 0.0
        enrollPCMBuffer.removeAll(keepingCapacity: false)
        pendingGuardian = nil
        pendingAutoResumeAfterReconnect = false
        saveCheckpoint(nil)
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

    private func sendScreenFrame(_ frame: SkyScreenFrame, passive: Bool = false) {
        guard isActive else { return }
        if let img = NSImage(data: frame.jpegData) {
            self.latestPreviewImage = img
        }
        Task { [weak self] in
            guard let self else { return }
            await self.sendScreenFrameNow(frame, passive: passive)
        }
    }

    private func sendScreenFrameNow(_ frame: SkyScreenFrame, passive: Bool = false) async {
        guard isActive else { return }
        if let img = NSImage(data: frame.jpegData) {
            self.latestPreviewImage = img
        }
        if let json = try? SkyRealtimeWire.encodeScreenFrame(frame, passive: passive) {
            try? await self.sendText(json)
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
                    let msg = "Sky 连接断开：\(error.localizedDescription)"
                    lastError = msg
                    isExecutingActions = false
                    if reconnectAttempts < 5 {
                        reconnectAttempts += 1
                        let attempt = reconnectAttempts
                        let hadActiveTask = (activeCheckpoint?.active == true)
                        pendingAutoResumeAfterReconnect = hadActiveTask && autoResumeLongTasks
                        status = "Reconnecting (\(attempt)/5)…"
                        appendLog(.system, "🔄 \(msg) — 2 秒后自动重连并恢复历史上下文（第 \(attempt)/5 次）")
                        let ep = lastEndpoint
                        let mdl = resolvedModelName.isEmpty ? lastModelRequested : resolvedModelName
                        let mic = isMicEnabled || lastMicEnabledRequested
                        try? await Task.sleep(nanoseconds: 2_000_000_000)
                        if isActive {
                            start(endpoint: ep, model: mdl, enableMic: mic, isReconnect: true)
                        }
                    } else {
                        status = "Disconnected"
                        isActive = false
                        appendLog(.guardian, "❌ \(msg)")
                    }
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
            reconnectAttempts = 0
            status = "Live · Watching screen"
            autoEnrollSavedVoiceprintIfPresent()
            if pendingAutoResumeAfterReconnect, let ck = activeCheckpoint, ck.active, !ck.goal.isEmpty {
                pendingAutoResumeAfterReconnect = false
                appendLog(.system, "♻️ 断连已恢复，自动续跑原目标（已累计 \(ck.totalSteps) 步）：\(ck.goal)")
                Task { [weak self] in
                    guard let self, self.isActive else { return }
                    try? await Task.sleep(nanoseconds: 800_000_000)
                    if self.hasScreenPermission,
                       let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false) {
                        await self.sendScreenFrameNow(fresh, passive: false)
                    }
                    let resumePrompt = "[断点自动恢复] 网络重连已恢复上下文（已完成约 \(ck.totalSteps) 步）。请看最新屏幕，继续推进原目标：「\(ck.goal)」，直到完整达成再调用 finish_task。"
                    if let msg = try? SkyRealtimeWire.encodeJSON(["type": "input_text", "text": resumePrompt]) {
                        try? await self.sendText(msg)
                    }
                }
            }

        case "speaker.enrolled":
            voiceprintEnrolled = true
            isEnrollingVoiceprint = false
            voiceprintProgress = 1.0
            let backend = (root["backend"] as? String) ?? "campplus"
            voiceprintBackend = backend.uppercased()
            let thr = (root["threshold"] as? NSNumber)?.doubleValue ?? 0.50
            status = "声纹已锁 (\(voiceprintBackend))"
            appendLog(.system, String(format: "声纹锁定成功（%@，阈值 %.2f），已自动过滤旁人声音", voiceprintBackend, thr))
            syncOverlay()

        case "speaker.cleared":
            voiceprintEnrolled = false
            isEnrollingVoiceprint = false
            voiceprintProgress = 0.0
            status = "Live · Watching screen"
            appendLog(.system, "声纹锁已清除")
            syncOverlay()

        case "speaker.enroll_failed":
            isEnrollingVoiceprint = false
            voiceprintProgress = 0.0
            let err = (root["error"] as? String) ?? "enrollment failed"
            lastError = "声纹录入失败：\(err)"
            appendLog(.system, "声纹录入失败（\(err)），请靠近麦克风正常说满 3 秒重试")
            syncOverlay()

        case "input_audio_buffer.speaker_rejected", "speaker.rejected":
            bystanderBlockedCount += 1
            status = "已过滤旁人语音 (#\(bystanderBlockedCount))"
            syncOverlay()

        case "screen.memory.updated":
            memoryHUD.framesIngested = (root["frames_ingested"] as? NSNumber)?.intValue ?? memoryHUD.framesIngested
            memoryHUD.liveFramesInjected = (root["live_frames_injected"] as? NSNumber)?.intValue ?? memoryHUD.liveFramesInjected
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
                    savePersistedTurn(role: "user", content: segText)
                    saveCheckpoint(ActiveTaskCheckpoint(goal: segText, totalSteps: 0, active: true))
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
            if !respID.isEmpty,
               let bubbleID = assistantBubbleByResponseID[respID],
               let idx = logs.firstIndex(where: { $0.id == bubbleID }) {
                savePersistedTurn(role: "assistant", content: logs[idx].text)
            } else if let id = activeAssistantLogID,
                      let idx = logs.firstIndex(where: { $0.id == id }) {
                savePersistedTurn(role: "assistant", content: logs[idx].text)
            }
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
            let hasDone = (root["has_done"] as? Bool) ?? parsed.contains { $0.kind == "done" }
            if hasDone {
                saveCheckpoint(nil)
            } else if var ck = activeCheckpoint {
                ck.totalSteps += 1
                saveCheckpoint(ck)
            }
            let summary = Self.compactCommandSummary(parsed)
            appendLog(.action, summary)
            runCommandBatch(batchID: batchID, commands: parsed)

        case "input_audio_buffer.speech_started":
            audioPlayer.stop()
            activeAudioResponseID = ""
            let wasThinkingOrActing =
                self.isExecutingActions ||
                self.status == "Thinking…" ||
                self.status.hasPrefix("Executing")
            status = "Listening…"
            // Sync any recent screen change PASSIVELY when the user starts
            // speaking so the upcoming voice command sees the exact screen
            // WITHOUT hijacking an in-flight thinking/tool generation!
            if hasScreenPermission && !wasThinkingOrActing {
                Task { [weak self] in
                    guard let self, self.isActive else { return }
                    if let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: true) {
                        await self.sendScreenFrameNow(fresh, passive: true)
                    }
                }
            }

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
            pendingAutoResumeAfterReconnect = false
            saveCheckpoint(nil)
            status = "Live · Interrupted"

        case "computer.step_limit_reached":
            let reason = (root["reason"] as? String) ?? "step_limit"
            let steps = (root["steps"] as? NSNumber)?.intValue ?? 0
            let goal = (root["goal"] as? String) ?? (activeCheckpoint?.goal ?? "")
            status = "Live · Watching screen"
            if reason == "duplicate_action_loop_guard" {
                saveCheckpoint(nil)
                appendLog(.system, "已停止重复动作循环（第 \(steps) 步），你可以直接告诉我下一步怎么操作。")
            } else if autoResumeLongTasks && isActive && !goal.isEmpty {
                let totalSoFar = max(steps, activeCheckpoint?.totalSteps ?? steps)
                saveCheckpoint(ActiveTaskCheckpoint(goal: goal, totalSteps: totalSoFar, active: true))
                appendLog(.system, "♻️ 已完成本轮 \(steps) 步检查点（累计 \(totalSoFar) 步），1 秒后自动续跑下一轮 \(maxStepsLimit) 步…（双击 Esc 可随时停止）")
                status = "自动续跑中…"
                Task { [weak self] in
                    guard let self, self.isActive, self.autoResumeLongTasks else { return }
                    try? await Task.sleep(nanoseconds: 1_000_000_000)
                    guard self.isActive, self.autoResumeLongTasks else { return }
                    if self.hasScreenPermission,
                       let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false) {
                        await self.sendScreenFrameNow(fresh, passive: false)
                    }
                    if let msg = try? SkyRealtimeWire.encodeJSON(["type": "input_text", "text": "继续"]) {
                        try? await self.sendText(msg)
                    }
                }
            } else {
                appendLog(.system, "已达本轮最大操作步数（\(steps) 步），说「继续」可接着执行。")
            }

        case "computer.status":
            let phase = (root["phase"] as? String) ?? ""
            let detail = (root["detail"] as? String) ?? ""
            if phase == "retrying_error" || phase == "nudging_parse_error" || phase == "nudging_stall" {
                status = "自动重试中…"
                if !detail.isEmpty { appendLog(.system, "🔄 \(detail)") }
            } else if phase == "no_pixel_change" {
                status = "视觉无变化 · 重新校准中…"
                if !detail.isEmpty { appendLog(.system, "⚠️ \(detail)") }
            } else if phase == "stopped_after_retries" || phase == "visual_error" || phase == "safety_blocked" {
                isExecutingActions = false
                status = "Live · Watching screen"
                if !detail.isEmpty { appendLog(.guardian, "⚠️ \(detail)") }
            } else if !detail.isEmpty {
                appendLog(.system, detail)
            }
            syncOverlay()

        case "error", "response.failed":
            let msg = SkyRealtimeWire.extractServerErrorMessage(from: root)
            lastError = msg
            isExecutingActions = false
            humanGuard.setAgentExecuting(false)
            status = "Error · Ready"
            appendLog(.guardian, "❌ 执行/推理报错：\(msg)")
            syncOverlay()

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
            let touchesDesktop = commands.contains {
                $0.kind != "web_search" && $0.kind != "fetch_url" &&
                $0.kind != "shell" && $0.kind != "done"
            }
            let launchedAppOrURL = commands.contains { $0.kind == "open_url" || $0.kind == "open_app" }
            // Snapshot exact pre-action screen pixels BEFORE moving mouse/keys
            // so we can prove with ground-truth pixel diff whether the action landed!
            let preBaseline: SkyActionBaseline?
            if touchesDesktop && self.hasScreenPermission {
                preBaseline = await self.screenCapture.captureActionBaseline()
            } else {
                preBaseline = nil
            }

            let outcome = await self.executor.executeBatch(commands, overlay: self.overlay)
            self.humanGuard.setAgentExecuting(false)
            self.isExecutingActions = false

            for r in outcome.results {
                if r.kind == "done", let summary = r.output, !summary.isEmpty {
                    let alreadyShown = self.logs.last?.role == .assistant &&
                        self.logs.last?.text.trimmingCharacters(in: .whitespacesAndNewlines) ==
                        summary.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !alreadyShown {
                        self.appendLog(.assistant, summary)
                    }
                    self.savePersistedTurn(role: "assistant", content: summary)
                } else if let out = r.output, !out.isEmpty, r.kind != "done" {
                    let preview = String(out.prefix(240))
                    self.appendLog(.action, "[\(r.kind) ✓] \(preview)")
                } else if let err = r.error, !err.isEmpty {
                    self.appendLog(.action, "[\(r.kind) ✗] \(err)")
                }
            }

            if outcome.aborted {
                self.status = "Paused (user control)"
                let abortPayload: [String: Any] = [
                    "type": "computer.command.results",
                    "batch_id": batchID,
                    "aborted": true,
                    "has_done": false,
                    "results": outcome.results.map { r -> [String: Any] in
                        var d: [String: Any] = ["index": r.index, "kind": r.kind, "ok": r.ok]
                        if let out = r.output, !out.isEmpty { d["output"] = out }
                        if let err = r.error { d["error"] = err }
                        return d
                    },
                ]
                if let json = try? SkyRealtimeWire.encodeJSON(abortPayload) {
                    try? await self.sendText(json)
                }
                return
            }

            // Full-duplex fast pipelined post-action observation:
            // - Read-only info tools (`web_search`, `fetch_url`, `shell`) don't
            //   change desktop pixels -> return immediately (< 5 ms)!
            // - Desktop actions use adaptive early-settle sensing (~100 ms for
            //   click/drag/type; ~220-380 ms early return for open_app/open_url)
            //   + ground-truth before-vs-after pixel diff verification!
            let lastClickPoint: CGPoint? = {
                guard let screen = NSScreen.screens.first else { return nil }
                let sw = Double(screen.frame.width)
                let sh = Double(screen.frame.height)
                for cmd in commands.reversed() {
                    if (cmd.kind == "click" || cmd.kind == "double_click" || cmd.kind == "right_click"),
                       let x = cmd.x, let y = cmd.y {
                        return SkyDesktopExecutor.resolveLogicalPoint(
                            x: x, y: y, screenWidth: sw, screenHeight: sh
                        )
                    }
                }
                return nil
            }()

            let postFrame: SkyScreenFrame?
            let visualDiff: SkyActionVisualDiff?
            if touchesDesktop && self.hasScreenPermission {
                let res = await self.screenCapture.captureSettledFrameAfterAction(
                    launchedAppOrURL: launchedAppOrURL,
                    baseline: preBaseline,
                    lastClickPoint: lastClickPoint
                )
                postFrame = res.frame
                visualDiff = res.diff
            } else {
                postFrame = nil
                visualDiff = nil
            }

            if let vd = visualDiff, !vd.screenChanged && !outcome.hasDone {
                self.appendLog(.system, "⚠️ 屏幕像素无变化 (changed_cells=\(vd.changedCells)) — 已通知 Sky 重新校准焦点/工具")
            }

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
            if let vd = visualDiff {
                payload["screen_changed"] = vd.screenChanged
                payload["changed_cells"] = vd.changedCells
                payload["changed_tiles"] = vd.changedTiles
                payload["pixel_diff_mad"] = (vd.globalMAD * 100.0).rounded() / 100.0
                payload["front_app_changed"] = vd.frontAppChanged
                payload["window_title_changed"] = vd.windowTitleChanged
            }
            if let f = postFrame {
                if let img = NSImage(data: f.jpegData) {
                    self.latestPreviewImage = img
                }
                let safeJPEG = SkyRealtimeWire.shrinkJPEGIfNeeded(f.jpegData)
                payload["image"] = "data:image/jpeg;base64," + safeJPEG.base64EncodedString()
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
            do {
                let json = try SkyRealtimeWire.encodeJSON(payload)
                do {
                    try await self.sendText(json)
                } catch {
                    // Transient WebSocket write failure: retry once after 150 ms
                    // before surfacing explicit error to the user (never silent hang!).
                    try? await Task.sleep(nanoseconds: 150_000_000)
                    try await self.sendText(json)
                }
                self.status = outcome.hasDone ? "Live · Done" : "Live · Observing result…"
            } catch {
                let errMsg = "指令结果回传失败：\(error.localizedDescription)"
                self.lastError = errMsg
                self.status = "回传失败"
                self.appendLog(.guardian, "❌ \(errMsg)")
            }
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

    // Continuous 16 kHz mono PCM16 capture via AVCaptureSession -> works cleanly
    // across ALL macOS mics (USB 48 kHz 2ch, Built-in 44.1 kHz, headsets, AirPods)
    // without AUHAL sample-rate mismatch or silence!
    private func startMicrophone() {
        stopMicrophone()
        refreshAudioInputDevices()

        let auth = AVCaptureDevice.authorizationStatus(for: .audio)
        if auth == .notDetermined {
            Task { [weak self] in
                let granted = await AVCaptureDevice.requestAccess(for: .audio)
                await MainActor.run {
                    guard let self, self.isActive else { return }
                    if granted {
                        self.startMicrophone()
                    } else {
                        self.lastError = "麦克风权限被拒绝，请在「系统设置 → 隐私与安全性 → 麦克风」中允许 ummmlx。"
                    }
                }
            }
            return
        }
        guard auth == .authorized else {
            lastError = "未获得麦克风权限，请在「系统设置 → 隐私与安全性 → 麦克风」中勾选 ummmlx。"
            return
        }
        guard let device = SkyAudioInputDevices.resolveDevice(uid: selectedMicUID) else {
            lastError = "未找到可用的麦克风设备。"
            return
        }

        do {
            let cap = try SkyCaptureMicSession(device: device) { [weak self] pcmData, level in
                Task { @MainActor [weak self] in
                    guard let self, self.isActive, self.isMicEnabled else { return }
                    self.micLevel = level
                    if self.isEnrollingVoiceprint {
                        self.consumeVoiceprintChunk(pcmData)
                        return
                    }
                    if let msg = try? SkyRealtimeWire.encodeJSON([
                        "type": "input_audio_buffer.append",
                        "audio": pcmData.base64EncodedString(),
                    ]) {
                        try? await self.sendText(msg)
                    }
                }
            }
            cap.start()
            self.micSession = cap
            self.isMicEnabled = true
            self.lastError = nil
        } catch {
            self.lastError = "麦克风启动失败（\(device.localizedName)）：\(error.localizedDescription)"
        }
    }

    func beginVoiceprintEnrollment() {
        guard isActive else { return }
        lastError = nil
        lastVoiceprintTranscript = ""
        enrollPCMBuffer.removeAll(keepingCapacity: true)
        voiceprintProgress = 0.0
        isEnrollingVoiceprint = true
        status = "请朗读示例句录声纹 (5s)…"
        appendLog(.system, "开始录制 5 秒个人声纹（当前麦：\(selectedMicName)），请正常语速朗读：\(Self.voiceprintSamplePrompt)")
        if !isMicEnabled {
            setMicEnabled(true)
        }
    }

    func cancelVoiceprintEnrollment() {
        isEnrollingVoiceprint = false
        voiceprintProgress = 0.0
        enrollPCMBuffer.removeAll(keepingCapacity: false)
        status = voiceprintEnrolled ? "声纹已锁 (\(voiceprintBackend))" : "Live · Watching screen"
    }

    func clearVoiceprint() {
        isEnrollingVoiceprint = false
        voiceprintProgress = 0.0
        enrollPCMBuffer.removeAll(keepingCapacity: false)
        try? FileManager.default.removeItem(at: Self.voiceprintStorageURL)
        voiceprintEnrolled = false
        Task { [weak self] in
            guard let self, self.isActive else { return }
            if let msg = try? SkyRealtimeWire.encodeSpeakerEnroll(pcm16Data: nil) {
                try? await self.sendText(msg)
            }
        }
    }

    private func consumeVoiceprintChunk(_ pcmData: Data) {
        enrollPCMBuffer.append(pcmData)
        voiceprintProgress = min(1.0, Double(enrollPCMBuffer.count) / Double(Self.enrollTargetBytes))
        let secsLeft = max(0.0, Double(Self.enrollTargetBytes - enrollPCMBuffer.count) / 32_000.0)
        status = String(format: "录声纹中 %.1fs…", secsLeft)
        guard enrollPCMBuffer.count >= Self.enrollTargetBytes else { return }
        let captured = Self.normalizePCM16(Data(enrollPCMBuffer.prefix(Self.enrollTargetBytes)), targetRMS: 0.10, maxGain: 40.0)
        enrollPCMBuffer.removeAll(keepingCapacity: false)
        isEnrollingVoiceprint = false
        voiceprintProgress = 1.0
        status = "正在验证录音清晰度并绑定 CAM++ 声纹…"
        try? captured.write(to: Self.voiceprintStorageURL, options: .atomic)
        let endpoint = self.lastEndpoint
        let micName = self.selectedMicName
        Task { [weak self] in
            guard let self, self.isActive else { return }
            if let msg = try? SkyRealtimeWire.encodeSpeakerEnroll(pcm16Data: captured, threshold: Self.voiceprintThreshold) {
                try? await self.sendText(msg)
            }
            if let heard = await Self.transcribeVoiceprintCheck(pcm16: captured, baseEndpoint: endpoint, model: self.resolvedModelName) {
                self.lastVoiceprintTranscript = heard
                let hits = ["天气", "不错", "浏览器", "消息", "谢谢"].filter { heard.contains($0) }.count
                if hits >= 2 {
                    self.appendLog(.system, "✅ 声纹自检通过（\(micName) 听清：「\(heard)」）")
                } else {
                    self.appendLog(.guardian, "⚠️ 声纹录音较模糊（\(micName) 识别为：「\(heard)」），建议在顶部切换麦克风后点「声纹已锁 → 重新录制声纹」")
                }
            }
        }
    }

    private static func transcribeVoiceprintCheck(pcm16: Data, baseEndpoint: String, model: String) async -> String? {
        let modelId = model.isEmpty ? "deepseek-v41-native" : model
        guard var comps = URLComponents(string: baseEndpoint) else { return nil }
        if comps.scheme == "ws" { comps.scheme = "http" }
        else if comps.scheme == "wss" { comps.scheme = "https" }
        comps.path = "/v1/audio/transcriptions"
        comps.queryItems = nil
        guard let url = comps.url else { return nil }

        // Wrap raw 16 kHz mono PCM16 in a standard 44-byte RIFF/WAVE header.
        var wav = Data(capacity: 44 + pcm16.count)
        let dataSize = UInt32(pcm16.count)
        let riffSize = UInt32(36 + pcm16.count)
        func appendLE32(_ v: UInt32) { var x = v.littleEndian; wav.append(Data(bytes: &x, count: 4)) }
        func appendLE16(_ v: UInt16) { var x = v.littleEndian; wav.append(Data(bytes: &x, count: 2)) }
        wav.append(contentsOf: "RIFF".utf8); appendLE32(riffSize)
        wav.append(contentsOf: "WAVE".utf8)
        wav.append(contentsOf: "fmt ".utf8); appendLE32(16); appendLE16(1); appendLE16(1)
        appendLE32(16_000); appendLE32(32_000); appendLE16(2); appendLE16(16)
        wav.append(contentsOf: "data".utf8); appendLE32(dataSize)
        wav.append(pcm16)

        let boundary = "----UmmVoiceprintCheck\(UUID().uuidString.prefix(8))"
        var body = Data()
        body.append(contentsOf: "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"vp.wav\"\r\nContent-Type: audio/wav\r\n\r\n".utf8)
        body.append(wav)
        body.append(contentsOf: "\r\n--\(boundary)\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n\(modelId)\r\n--\(boundary)--\r\n".utf8)

        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 10
        cfg.connectionProxyDictionary = [:]
        let sess = URLSession(configuration: cfg)
        defer { sess.finishTasksAndInvalidate() }
        var req = URLRequest(url: url, timeoutInterval: 10)
        req.httpMethod = "POST"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        guard let (data, resp) = try? await sess.data(for: req),
              let http = resp as? HTTPURLResponse,
              (200...299).contains(http.statusCode),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let text = obj["text"] as? String else {
            return nil
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func normalizePCM16(_ pcm: Data, targetRMS: Double, maxGain: Double) -> Data {
        let n = pcm.count / 2
        guard n > 0 else { return pcm }
        var sumSq: Double = 0.0
        pcm.withUnsafeBytes { rawBuf in
            let src = rawBuf.bindMemory(to: Int16.self)
            for i in 0..<n {
                let s = Double(src[i]) / 32768.0
                sumSq += s * s
            }
        }
        let rms = sqrt(sumSq / Double(n))
        guard rms > 0.0002 else { return pcm }
        let g = min(maxGain, max(1.0, targetRMS / rms))
        var out = Data(count: pcm.count)
        pcm.withUnsafeBytes { rawBuf in
            out.withUnsafeMutableBytes { dstBuf in
                let src = rawBuf.bindMemory(to: Int16.self)
                let dst = dstBuf.bindMemory(to: Int16.self)
                for i in 0..<n {
                    let v = (Double(src[i]) / 32768.0) * g
                    let limited = tanh(v * 1.15) / 1.15
                    dst[i] = Int16(max(-32767.0, min(32767.0, limited * 32767.0)))
                }
            }
        }
        return out
    }

    private func autoEnrollSavedVoiceprintIfPresent() {
        guard let saved = try? Data(contentsOf: Self.voiceprintStorageURL),
              saved.count >= 12_800 else { return }
        Task { [weak self] in
            guard let self, self.isActive else { return }
            if let msg = try? SkyRealtimeWire.encodeSpeakerEnroll(pcm16Data: saved, threshold: Self.voiceprintThreshold) {
                try? await self.sendText(msg)
            }
        }
    }

    private func stopMicrophone() {
        if let cap = micSession {
            cap.stop()
            micSession = nil
        }
        micLevel = 0.0
    }
}

/// Studio-grade AVCaptureSession microphone pipeline outputting clean 16 kHz
/// mono PCM16 chunks regardless of hardware sample rate (44.1 / 48 kHz) or
/// channel count (1ch / 2ch USB wireless mics).
private final class SkyCaptureMicSession: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "dev.umminfer.sky.mic", qos: .userInteractive)
    private let onPCM16: @Sendable (Data, Double) -> Void
    private var pending = Data()
    private var hpPrevX: Double = 0.0
    private var hpPrevY: Double = 0.0
    private static let chunkBytes = 3_200  // exact 100 ms @ 16 kHz mono PCM16

    init(device: AVCaptureDevice, onPCM16: @escaping @Sendable (Data, Double) -> Void) throws {
        self.onPCM16 = onPCM16
        super.init()
        session.beginConfiguration()
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else {
            session.commitConfiguration()
            throw NSError(domain: "SkyCaptureMic", code: 1, userInfo: [NSLocalizedDescriptionKey: "无法添加音频输入设备"])
        }
        session.addInput(input)

        let output = AVCaptureAudioDataOutput()
        output.audioSettings = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16_000,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            throw NSError(domain: "SkyCaptureMic", code: 2, userInfo: [NSLocalizedDescriptionKey: "无法配置 16 kHz 音频输出"])
        }
        session.addOutput(output)
        output.setSampleBufferDelegate(self, queue: queue)
        session.commitConfiguration()
    }

    func start() {
        queue.async { [session] in
            if !session.isRunning {
                session.startRunning()
            }
        }
    }

    func stop() {
        queue.async { [session] in
            if session.isRunning {
                session.stopRunning()
            }
        }
    }

    // Pure natural PCM16 with ONLY a gentle 80 Hz DC/rumble high-pass filter
    // (fixed 1.0x gain — ZERO chunk-by-chunk dynamic AGC pumping!).
    // Keeping natural silence-to-speech dynamics lets Fish ATD endpoint crisply
    // in <300 ms and lets FireRedASR2-LLM hear clean, undistorted consonants;
    // server-side realtime_api.cpp applies constant utterance-level gain.
    private func processCleanPCM16(_ rawChunk: Data) -> (Data, Double) {
        let n = rawChunk.count / 2
        guard n > 0 else { return (rawChunk, 0.0) }
        var out = Data(count: rawChunk.count)
        var sumSq: Double = 0.0
        rawChunk.withUnsafeBytes { rawBuf in
            out.withUnsafeMutableBytes { dstBuf in
                let src = rawBuf.bindMemory(to: Int16.self)
                let dst = dstBuf.bindMemory(to: Int16.self)
                var px = hpPrevX
                var py = hpPrevY
                for i in 0..<n {
                    let x = Double(src[i]) / 32768.0
                    let y = 0.968 * (py + x - px)  // ~80 Hz 1-pole HPF at 16 kHz
                    px = x
                    py = y
                    sumSq += y * y
                    let q = max(-32767.0, min(32767.0, y * 32767.0))
                    dst[i] = Int16(q)
                }
                hpPrevX = px
                hpPrevY = py
            }
        }
        let rms = sqrt(sumSq / Double(n))
        // Visual meter scales softly so even quiet laptop mics visibly respond.
        let level = min(1.0, rms * 18.0)
        return (out, level)
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        var blockBuffer: CMBlockBuffer?
        var audioBufferList = AudioBufferList(
            mNumberBuffers: 1,
            mBuffers: AudioBuffer(mNumberChannels: 1, mDataByteSize: 0, mData: nil)
        )
        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: &audioBufferList,
            bufferListSize: MemoryLayout<AudioBufferList>.size,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr,
              let ptr = audioBufferList.mBuffers.mData,
              audioBufferList.mBuffers.mDataByteSize > 0 else {
            return
        }
        pending.append(ptr.assumingMemoryBound(to: UInt8.self), count: Int(audioBufferList.mBuffers.mDataByteSize))
        while pending.count >= Self.chunkBytes {
            let slice = Data(pending.prefix(Self.chunkBytes))
            pending.removeFirst(Self.chunkBytes)
            let (clean, level) = processCleanPCM16(slice)
            onPCM16(clean, level)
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
                Menu {
                    Button {
                        sky.selectMicrophone(uid: "")
                    } label: {
                        HStack {
                            Text("跟随系统默认")
                            if sky.selectedMicUID.isEmpty {
                                Image(systemName: "checkmark")
                            }
                        }
                    }
                    Divider()
                    ForEach(sky.availableMics) { dev in
                        Button {
                            sky.selectMicrophone(uid: dev.uid)
                        } label: {
                            HStack {
                                Text(dev.isVirtual ? "\(dev.name) (虚拟)" : dev.name)
                                if dev.uid == sky.selectedMicUID {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                    Divider()
                    Button("刷新设备列表") {
                        sky.refreshAudioInputDevices()
                    }
                } label: {
                    HStack(spacing: 4) {
                        Circle()
                            .fill(sky.micLevel > 0.04 ? Color.green : Color.secondary.opacity(0.4))
                            .frame(width: 7, height: 7)
                        Text(sky.selectedMicName)
                            .font(.system(size: 11))
                            .lineLimit(1)
                            .frame(maxWidth: 135)
                    }
                }
                .menuStyle(.borderedButton)
                .controlSize(.small)
                .help("选择麦克风输入设备（默认跟随系统，支持任意 USB / 无线 / 内置麦克风）")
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
                if sky.isEnrollingVoiceprint {
                    Button {
                        sky.cancelVoiceprintEnrollment()
                    } label: {
                        Label(String(format: "录声纹 %d%%", Int(sky.voiceprintProgress * 100)),
                              systemImage: "waveform.badge.mic")
                            .font(.system(size: 11, weight: .semibold))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.purple)
                    .controlSize(.small)
                } else if sky.voiceprintEnrolled {
                    Menu {
                        Button("重新录制声纹 (5s)") {
                            sky.beginVoiceprintEnrollment()
                        }
                        Button("清除声纹锁", role: .destructive) {
                            sky.clearVoiceprint()
                        }
                    } label: {
                        Label("声纹已锁", systemImage: "person.wave.2.fill")
                            .font(.system(size: 11, weight: .medium))
                    }
                    .menuStyle(.borderedButton)
                    .tint(.green)
                    .controlSize(.small)
                } else {
                    Button {
                        sky.beginVoiceprintEnrollment()
                    } label: {
                        Label("录声纹", systemImage: "person.wave.2")
                            .font(.system(size: 11, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .tint(.purple)
                    .controlSize(.small)
                }
                Menu {
                    Button("默认 1000 步") { sky.setMaxStepsLimit(1000) }
                    Button("长程 2000 步") { sky.setMaxStepsLimit(2000) }
                    Button("极限 5000 步") { sky.setMaxStepsLimit(5000) }
                    Divider()
                    Button(sky.autoResumeLongTasks ? "✓ 满步/断连自动续跑（已开启）" : "开启满步/断连自动续跑") {
                        sky.setAutoResumeLongTasks(!sky.autoResumeLongTasks)
                    }
                    Divider()
                    Button(sky.reasoningEffort == "none" ? "✓ 极速直出 (推荐·免截断)" : "极速直出 (none)") {
                        sky.setReasoningEffort("none")
                    }
                    Button(sky.reasoningEffort == "low" ? "✓ 轻量思考 (low)" : "轻量思考 (low)") {
                        sky.setReasoningEffort("low")
                    }
                    Button(sky.reasoningEffort == "medium" ? "✓ 深度思考 (medium)" : "深度思考 (medium)") {
                        sky.setReasoningEffort("medium")
                    }
                    Divider()
                    Button("清空历史 / 新对话", role: .destructive) { sky.clearHistory() }
                } label: {
                    Label(sky.autoResumeLongTasks ? "\(sky.maxStepsLimit)步·续" : "\(sky.maxStepsLimit)步",
                          systemImage: "infinity")
                        .font(.system(size: 11, weight: .medium))
                }
                .menuStyle(.borderedButton)
                .tint(sky.autoResumeLongTasks ? .orange : .cyan)
                .controlSize(.small)
                .help("默认 1000 步且支持满步/断连自动续跑（通宵长程任务，双击 Esc 随时叫停），也可清空历史开始新对话")
                Button("Stop (2×Esc)") {
                    sky.triggerHumanInterrupt(reason: "stop_button")
                }
                .buttonStyle(.bordered)
                .tint(.red)
                .controlSize(.small)
            }

            if sky.isEnrollingVoiceprint {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Image(systemName: "waveform.badge.mic")
                            .foregroundStyle(.purple)
                        Text("正在录制个人声纹（CAM++）— 请用平时正常语速朗读下面这句话：")
                            .font(.system(size: 12, weight: .semibold))
                        Spacer()
                        Button("取消") {
                            sky.cancelVoiceprintEnrollment()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                    Text(SkyLiveController.voiceprintSamplePrompt)
                        .font(.system(size: 16, weight: .bold))
                        .foregroundStyle(.primary)
                        .padding(.vertical, 6)
                        .padding(.horizontal, 10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.purple.opacity(0.10))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                    HStack(spacing: 12) {
                        ProgressView(value: sky.voiceprintProgress)
                            .tint(.purple)
                        HStack(spacing: 4) {
                            Image(systemName: "mic.fill")
                                .font(.system(size: 10))
                                .foregroundStyle(sky.micLevel > 0.08 ? .green : .orange)
                            ProgressView(value: sky.micLevel)
                                .frame(width: 72)
                                .tint(sky.micLevel > 0.08 ? .green : .orange)
                            Text(sky.micLevel > 0.08 ? "音量正常" : "请大声一点")
                                .font(.system(size: 10))
                                .foregroundStyle(sky.micLevel > 0.08 ? .green : .orange)
                        }
                    }
                }
                .padding(10)
                .background(Color.purple.opacity(0.08))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.purple.opacity(0.45), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 8))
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

            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 8) {
                    if let preview = sky.latestPreviewImage {
                        Image(nsImage: preview)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .frame(width: 210, height: 132)
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8)
                                    .stroke(Color.cyan.opacity(0.40), lineWidth: 1)
                            )
                    } else {
                        VStack(spacing: 6) {
                            Image(systemName: sky.hasScreenPermission ? "display" : "lock.shield")
                                .font(.system(size: 22))
                                .foregroundStyle(sky.hasScreenPermission ? .cyan : .orange)
                            Text(sky.hasScreenPermission ? "实时画面就绪中…" : "待授权录屏")
                                .font(.system(size: 11))
                                .foregroundStyle(.secondary)
                        }
                        .frame(width: 210, height: 132)
                        .background(Color.primary.opacity(0.04))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .stroke(Color.primary.opacity(0.10), lineWidth: 1)
                        )
                    }
                    VStack(alignment: .leading, spacing: 5) {
                        Label(
                            sky.hasScreenPermission ? "录屏权限：已就绪" : "录屏权限：未授权",
                            systemImage: sky.hasScreenPermission ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                        )
                        .font(.system(size: 11))
                        .foregroundStyle(sky.hasScreenPermission ? .green : .orange)
                        Label(
                            sky.hasAccessibilityPermission ? "键鼠操控：已就绪" : "键鼠操控：未授权",
                            systemImage: sky.hasAccessibilityPermission ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                        )
                        .font(.system(size: 11))
                        .foregroundStyle(sky.hasAccessibilityPermission ? .green : .orange)
                        Label(
                            sky.voiceprintEnrolled
                                ? "声纹锁：\(sky.voiceprintBackend)（已过滤 \(sky.bystanderBlockedCount) 次）"
                                : "声纹锁：未开启",
                            systemImage: sky.voiceprintEnrolled ? "person.wave.2.fill" : "person.wave.2"
                        )
                        .font(.system(size: 11))
                        .foregroundStyle(sky.voiceprintEnrolled ? .green : .secondary)
                    }
                    .padding(8)
                    .frame(width: 210, alignment: .leading)
                    .background(Color.primary.opacity(0.03))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    Spacer(minLength: 0)
                }
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 6) {
                            if sky.logs.isEmpty {
                                VStack(spacing: 8) {
                                    Image(systemName: "waveform.and.magnifyingglass")
                                        .font(.system(size: 28))
                                        .foregroundStyle(.cyan.opacity(0.75))
                                    Text("边看屏幕 · 边说边做")
                                        .font(.system(size: 14, weight: .semibold))
                                    Text("直接开口说话，或在下方输入指令让 Sky 实时操控你的 Mac。")
                                        .font(.system(size: 12))
                                        .foregroundStyle(.secondary)
                                }
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 64)
                            }
                            ForEach(sky.logs) { item in
                                SkyLogRowView(item: item, roleColor: color(for: item.role))
                                    .id(item.id)
                            }
                            Color.clear
                                .frame(height: 1)
                                .id("sky-log-bottom")
                        }
                        .padding(8)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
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
            .frame(maxWidth: .infinity, maxHeight: .infinity)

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
