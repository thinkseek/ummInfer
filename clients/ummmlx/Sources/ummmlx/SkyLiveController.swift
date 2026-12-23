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
    var thinking: String = ""
    var isThinkingActive: Bool = false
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

    static func discoverServedModelInfo(baseEndpoint: String) async -> (id: String, visionGrid: SkyVisionGridSpec?)? {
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
              let first = list.first,
              let firstID = first["id"] as? String,
              !firstID.isEmpty else {
            return nil
        }
        let grid = (first["vision_grid"] as? [String: Any]).flatMap { SkyVisionGridSpec.parse(from: $0) }
        return (firstID, grid)
    }

    static func discoverServedModel(baseEndpoint: String) async -> String? {
        await discoverServedModelInfo(baseEndpoint: baseEndpoint)?.id
    }

    static let standardLocalEndpoints: [String] = [
        "http://127.0.0.1:43500/v1",
        "http://127.0.0.1:43510/v1",
        "http://127.0.0.1:30002/v1",
        "http://127.0.0.1:8080/v1",
    ]

    /// Probes `preferred` first; if unreachable, automatically falls back across
    /// standard local ummInfer gateways so stale saved ports never brick the client.
    static func discoverHealthyEndpoint(
        preferred: String
    ) async -> (endpoint: String, model: String, visionGrid: SkyVisionGridSpec?)? {
        var candidates: [String] = []
        let trimmed = preferred.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { candidates.append(trimmed) }
        for ep in standardLocalEndpoints where !candidates.contains(ep) {
            candidates.append(ep)
        }
        for ep in candidates {
            if let info = await discoverServedModelInfo(baseEndpoint: ep) {
                return (ep, info.id, info.visionGrid)
            }
        }
        return nil
    }

    static func buildWebSocketURL(baseEndpoint: String, model: String) -> URL? {
        guard var comps = URLComponents(string: baseEndpoint) else { return nil }
        if comps.scheme == "http" { comps.scheme = "ws" }
        else if comps.scheme == "https" { comps.scheme = "wss" }
        // Standard local gateway port pairs: 30002->30001, 30000->30001, 43500->43501, 43510->43511.
        // Production reverse proxies on 443/80 keep their unified port untouched.
        if comps.port == 30002 || comps.port == 30000 { comps.port = 30001 }
        else if comps.port == 43500 { comps.port = 43501 }
        else if comps.port == 43510 { comps.port = 43511 }
        comps.path = "/v1/realtime"
        comps.queryItems = [
            URLQueryItem(name: "intent", value: "transcription"),
            URLQueryItem(name: "model", value: model.isEmpty ? "deepseek-v41-native" : model),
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
        reasoningEffort: String = "none",
        fuseFrameQuery: Bool = true,
        asyncTools: Bool = true,
        skillProfile: String = "workspace",
        interleavedDualEngine: Bool = false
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
        let validProfiles: Set<String> = ["general", "workspace", "rts", "reflex", "board"]
        let resolvedProfile = validProfiles.contains(skillProfile) ? skillProfile : "workspace"
        var cu: [String: Any] = [
            "enabled": true,
            "visual_budget_tokens": visualBudgetTokens,
            "max_steps": maxSteps,
            "screen_width": screenWidth,
            "screen_height": screenHeight,
            "reasoning_effort": reasoningEffort,
            "fuse_frame_query": fuseFrameQuery,
            "async_tools": asyncTools,
            "action_preemption": asyncTools,
            "action_ttl_ms": 4000,
            "skill_profile": resolvedProfile,
        ]
        if interleavedDualEngine {
            cu["interleaved_dual_engine"] = true
        }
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

    static func encodeAsyncToolResult(
        batchID: String,
        kind: String,
        ok: Bool,
        summary: String = "",
        output: String = "",
        error: String = "",
        triggerTurn: Bool = true,
        frame: SkyScreenFrame? = nil
    ) throws -> String {
        var obj: [String: Any] = [
            "type": "computer.async.result",
            "batch_id": batchID,
            "kind": kind,
            "ok": ok,
            "trigger_turn": triggerTurn,
        ]
        if !summary.isEmpty { obj["summary"] = summary }
        if !output.isEmpty { obj["output"] = String(output.prefix(1400)) }
        if !ok && !error.isEmpty { obj["error"] = error }
        if let f = frame {
            let safeJPEG = shrinkJPEGIfNeeded(f.jpegData)
            obj["image"] = "data:image/jpeg;base64," + safeJPEG.base64EncodedString()
            obj["width"] = f.modelWidth
            obj["height"] = f.modelHeight
            obj["logical_width"] = f.logicalWidth
            obj["logical_height"] = f.logicalHeight
            obj["cursor_x"] = f.cursorX
            obj["cursor_y"] = f.cursorY
            obj["front_app"] = f.frontApp
            obj["window_title"] = f.windowTitle
            obj["focused_role"] = f.focusedRole
            if !f.axElements.isEmpty { obj["ax_elements"] = f.axElements }
            obj["secure_input"] = f.secureInput
            obj["frame_seq"] = f.frameSeq
        }
        return try encodeJSON(obj)
    }

    static func encodeAsyncToolCancel(
        batchID: String,
        reason: String = "user_cancelled",
        triggerTurn: Bool = false
    ) throws -> String {
        return try encodeJSON([
            "type": "computer.async.cancel",
            "batch_id": batchID,
            "reason": reason,
            "trigger_turn": triggerTurn,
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
            "width": frame.modelWidth,
            "height": frame.modelHeight,
            "logical_width": frame.logicalWidth,
            "logical_height": frame.logicalHeight,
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
    @Published var isThinking: Bool = false
    @Published var activeThinkingPreview: String = ""
    @Published var isUserSpeaking: Bool = false
    @Published var isHearingSound: Bool = false
    @Published var livePartialCaption: String = ""
    @Published var transientNotice: String?
    @Published var showScreenPreview: Bool = false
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
    @Published var selectedMicUID: String
    @Published var lastVoiceprintTranscript: String = ""
    @Published var maxStepsLimit: Int
    /// Opt-in toggle for overnight multi-thousand-step tasks.
    /// Defaults to `false` so finished prompts NEVER silently re-fire on reconnect.
    @Published var autoResumeLongTasks: Bool
    /// Default `"none"` gives ultra-fast (~0.2-0.5s) desktop control with zero
    /// mid-thought thinking-cap truncation; switchable in toolbar to `"low"` / `"medium"`.
    @Published var reasoningEffort: String
    /// Single-pass fused frame+query execution (default ON — eliminates redundant visual ingest prefills).
    @Published var fuseFrameQuery: Bool
    /// Full-duplex non-blocking background tool execution (`computer.async.result` / `cancel`).
    @Published var asyncToolsEnabled: Bool
    /// Active domain skill profile (`workspace` | `general` | `reflex` | `rts` | `board`).
    @Published var skillProfile: String
    /// Opt-in multi-GPU shared-KV interleaving (safely ignored by single-GPU servers).
    @Published var interleavedDualEngine: Bool
    /// Number of background async tools currently in flight.
    @Published var inFlightAsyncCount: Int = 0

    struct PersistedTurn: Codable, Equatable {
        let role: String
        let content: String
    }

    struct ActiveTaskCheckpoint: Codable, Equatable {
        var goal: String
        var totalSteps: Int
        var active: Bool
    }

    private let userDefaults: UserDefaults
    private let persistenceEnabled: Bool
    private var persistedTurns: [PersistedTurn] = []
    private var activeCheckpoint: ActiveTaskCheckpoint?
    private var currentGoalText: String = ""
    private var pendingAutoResumeAfterReconnect: Bool = false
    private var reconnectAttempts: Int = 0
    private var lastModelRequested: String = "deepseek-v41-native"
    private var lastMicEnabledRequested: Bool = true
    private var turnGeneration: UInt64 = 0
    private var connectGeneration: UInt64 = 0
    private var connectTask: Task<Void, Never>?
    private var activeBatchTask: Task<Void, Never>?
    private var activeMotorBatchID: String = ""
    private var latestActionEpoch: UInt64 = 0
    private var inFlightAsyncTasks: [String: Task<Void, Never>] = [:]
    private var autoResumeTask: Task<Void, Never>?
    private var hearingDecayTask: Task<Void, Never>?
    private var noticeClearTask: Task<Void, Never>?
    private var handledBatchIDs: Set<String> = []

    var activeCheckpointSnapshot: ActiveTaskCheckpoint? { activeCheckpoint }
    var currentTurnGeneration: UInt64 { turnGeneration }

    var isBusy: Bool {
        isExecutingActions ||
        inFlightAsyncCount > 0 ||
        isThinking ||
        status == "Thinking…" ||
        status.hasPrefix("Executing") ||
        status == "Speaking…" ||
        status == "Live · Observing result…" ||
        status == "思考中…" ||
        status == "自动重试中…" ||
        status == "重新校准中…" ||
        status == "自动续跑中…"
    }

    var shortStatusLabel: String {
        if !isActive { return "已断开" }
        if isEnrollingVoiceprint { return "录声纹" }
        if pendingGuardian != nil { return "待确认" }
        if isExecutingActions { return "执行中" }
        if isThinking || status == "Thinking…" || status == "思考中…" { return "思考中" }
        if status == "Live · Observing result…" { return "观察中" }
        if status == "Speaking…" { return "播报中" }
        if isUserSpeaking || status == "Listening…" { return "聆听中" }
        if status.hasPrefix("Reconnecting") { return "重连中" }
        if status.hasPrefix("Connecting") || status.hasPrefix("Discovering") { return "连接中" }
        if status == "已停止" || status.hasPrefix("Paused") || status.contains("Interrupted") { return "已停止" }
        if isMicEnabled { return "聆听中" }
        return "就绪"
    }

    private nonisolated static let explicitStopWords: Set<String> = [
        "停", "停下", "停一下", "停一停", "停止", "先停", "停手", "打住",
        "别画了", "不要画了", "别动", "不要动", "别点了", "不要点了",
        "别关了", "不要关了", "别玩了", "不要玩了", "不玩了", "取消", "暂停",
        "结束吧", "行了", "好了", "够了", "可以了", "不用了", "算了",
        "ok了", "ok 了", "行了 ok 了", "行了ok了", "好了好了", "行了行了",
        "stop", "cancel", "pause", "halt", "abort", "freeze", "never mind",
    ]

    nonisolated static func isExplicitStopCommand(_ text: String) -> Bool {
        let cleaned = text
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "。！!.，,？?"))
            .lowercased()
        return explicitStopWords.contains(cleaned)
    }

    nonisolated static func classifyPostActionSettle(_ commands: [SkyParsedCommand]) -> SkyPostActionSettleProfile {
        if commands.contains(where: { $0.kind == "open_url" || $0.kind == "open_app" }) {
            return .launch
        }
        let hasType = commands.contains(where: { $0.kind == "type" })
        let hasReturn = commands.contains(where: {
            $0.kind == "press" && ["return", "enter"].contains(($0.key ?? "").lowercased())
        })
        if hasType && hasReturn {
            return .transition
        }
        for cmd in commands where cmd.kind == "hotkey" {
            let norm = (cmd.keys ?? "").lowercased().replacingOccurrences(of: " ", with: "")
            if norm == "cmd+shift+5" || norm == "command+shift+5" ||
               norm == "cmd+t" || norm == "cmd+w" || norm == "cmd+shift+t" ||
               norm == "cmd+n" || norm == "cmd+tab" || norm == "cmd+space" ||
               norm == "cmd+[" || norm == "cmd+]" {
                return .transition
            }
        }
        if commands.contains(where: {
            $0.kind == "click" || $0.kind == "double_click" || $0.kind == "right_click" ||
            $0.kind == "hotkey" || $0.kind == "press"
        }) {
            // Pure arrow/WASD rapid game keystrokes stay ultra-fast (85 ms).
            let rapidKeys: Set<String> = ["up", "down", "left", "right", "w", "a", "s", "d"]
            let allRapid = commands.allSatisfy {
                $0.kind == "press" && rapidKeys.contains(($0.key ?? "").lowercased())
            }
            return allRapid ? .fast : .interactive
        }
        return .fast
    }

    var reasoningEffortShortLabel: String {
        switch reasoningEffort {
        case "low": return "轻思"
        case "medium": return "深思"
        default: return "直出"
        }
    }

    var skillProfileShortLabel: String {
        switch skillProfile {
        case "workspace": return "办公"
        case "reflex": return "极速"
        case "rts": return "策略"
        case "board": return "棋盘"
        default: return "通用"
        }
    }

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

    init(userDefaults: UserDefaults = .standard, persistenceEnabled: Bool = true) {
        self.userDefaults = userDefaults
        self.persistenceEnabled = persistenceEnabled
        self.selectedMicUID = userDefaults.string(forKey: "sky.captureMicUID") ?? ""
        let savedSteps = userDefaults.integer(forKey: "sky.maxStepsLimit")
        self.maxStepsLimit = savedSteps >= 20 ? min(savedSteps, 5000) : 1000
        if userDefaults.object(forKey: "sky.autoResumeLongTasks") == nil {
            self.autoResumeLongTasks = false
        } else {
            self.autoResumeLongTasks = userDefaults.bool(forKey: "sky.autoResumeLongTasks")
        }
        let savedEffort = userDefaults.string(forKey: "sky.reasoningEffort") ?? ""
        self.reasoningEffort = ["none", "low", "medium"].contains(savedEffort) ? savedEffort : "none"
        self.fuseFrameQuery = userDefaults.object(forKey: "sky.fuseFrameQuery") == nil
            ? true : userDefaults.bool(forKey: "sky.fuseFrameQuery")
        self.asyncToolsEnabled = userDefaults.object(forKey: "sky.asyncToolsEnabled") == nil
            ? true : userDefaults.bool(forKey: "sky.asyncToolsEnabled")
        let savedProfile = userDefaults.string(forKey: "sky.skillProfile") ?? ""
        self.skillProfile = ["general", "workspace", "rts", "reflex", "board"].contains(savedProfile)
            ? savedProfile : "workspace"
        self.interleavedDualEngine = userDefaults.bool(forKey: "sky.interleavedDualEngine")

        guard persistenceEnabled else { return }
        loadPersistedHistory()
        if self.autoResumeLongTasks,
           let data = try? Data(contentsOf: Self.checkpointStorageURL),
           let ck = try? JSONDecoder().decode(ActiveTaskCheckpoint.self, from: data),
           ck.active, !ck.goal.isEmpty {
            activeCheckpoint = ck
        } else {
            // Clear any stale checkpoint left over when auto-resume is off.
            try? FileManager.default.removeItem(at: Self.checkpointStorageURL)
        }
    }

    private func saveCheckpoint(_ ck: ActiveTaskCheckpoint?) {
        activeCheckpoint = ck
        guard persistenceEnabled else { return }
        if let ck, ck.active, !ck.goal.isEmpty {
            if let encoded = try? JSONEncoder().encode(ck) {
                try? encoded.write(to: Self.checkpointStorageURL, options: .atomic)
            }
        } else {
            try? FileManager.default.removeItem(at: Self.checkpointStorageURL)
        }
    }

    private func showNotice(_ text: String) {
        transientNotice = text
        noticeClearTask?.cancel()
        noticeClearTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 2_800_000_000)
            guard !Task.isCancelled, let self else { return }
            self.transientNotice = nil
            self.noticeClearTask = nil
        }
    }

    private func cancelInFlightTurnTasks(notifyServerAsyncCancel: Bool = true) {
        turnGeneration &+= 1
        autoResumeTask?.cancel()
        autoResumeTask = nil
        activeBatchTask?.cancel()
        activeBatchTask = nil
        let cancelledBatches = Array(inFlightAsyncTasks.keys)
        for (_, task) in inFlightAsyncTasks {
            task.cancel()
        }
        inFlightAsyncTasks.removeAll()
        inFlightAsyncCount = 0
        if notifyServerAsyncCancel && isActive && !cancelledBatches.isEmpty {
            Task { [weak self] in
                guard let self else { return }
                for bid in cancelledBatches {
                    if let msg = try? SkyRealtimeWire.encodeAsyncToolCancel(
                        batchID: bid,
                        reason: "user_cancelled",
                        triggerTurn: false
                    ) {
                        try? await self.sendText(msg)
                    }
                }
            }
        }
    }

    private func sendCurrentSessionUpdate(includeHistory: Bool = false) async throws {
        let histWire = includeHistory ? self.persistedHistoryWirePayload() : []
        let msg = try SkyRealtimeWire.encodeSessionUpdate(
            screenWidth: self.activeScreenW,
            screenHeight: self.activeScreenH,
            maxSteps: self.maxStepsLimit,
            audioOutputVoice: self.isVoiceReplyEnabled ? self.voiceName : nil,
            history: histWire,
            reasoningEffort: self.reasoningEffort,
            fuseFrameQuery: self.fuseFrameQuery,
            asyncTools: self.asyncToolsEnabled,
            skillProfile: self.skillProfile,
            interleavedDualEngine: self.interleavedDualEngine
        )
        try await self.sendText(msg)
    }

    func setSkillProfile(_ profile: String) {
        let clean = ["general", "workspace", "rts", "reflex", "board"].contains(profile) ? profile : "workspace"
        skillProfile = clean
        userDefaults.set(clean, forKey: "sky.skillProfile")
        showNotice("场景模式：\(skillProfileShortLabel)")
        guard isActive else { return }
        Task { [weak self] in
            try? await self?.sendCurrentSessionUpdate()
        }
    }

    func setFuseAndAsyncEnabled(fuse: Bool? = nil, asyncTools: Bool? = nil, interleaved: Bool? = nil) {
        if let f = fuse {
            fuseFrameQuery = f
            userDefaults.set(f, forKey: "sky.fuseFrameQuery")
        }
        if let a = asyncTools {
            asyncToolsEnabled = a
            userDefaults.set(a, forKey: "sky.asyncToolsEnabled")
        }
        if let i = interleaved {
            interleavedDualEngine = i
            userDefaults.set(i, forKey: "sky.interleavedDualEngine")
        }
        guard isActive else { return }
        Task { [weak self] in
            try? await self?.sendCurrentSessionUpdate()
        }
    }

    private func finishActiveThinking(responseID: String = "") {
        isThinking = false
        activeThinkingPreview = ""
        if !responseID.isEmpty,
           let bubbleID = assistantBubbleByResponseID[responseID],
           let idx = logs.firstIndex(where: { $0.id == bubbleID }) {
            logs[idx].isThinkingActive = false
        }
        for idx in logs.indices where logs[idx].isThinkingActive {
            logs[idx].isThinkingActive = false
        }
    }

    private static func makeThinkingPreview(_ raw: String) -> String {
        let collapsed = raw
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .split(whereSeparator: { $0.isWhitespace })
            .joined(separator: " ")
        if collapsed.count <= 140 {
            return collapsed
        }
        return "…" + String(collapsed.suffix(136))
    }

    func setAutoResumeLongTasks(_ enabled: Bool) {
        autoResumeLongTasks = enabled
        userDefaults.set(enabled, forKey: "sky.autoResumeLongTasks")
        if !enabled {
            autoResumeTask?.cancel()
            autoResumeTask = nil
            pendingAutoResumeAfterReconnect = false
        }
        showNotice(enabled ? "已开启自动续跑" : "已关闭自动续跑")
    }

    func setReasoningEffort(_ effort: String) {
        let clean = ["none", "low", "medium"].contains(effort) ? effort : "none"
        reasoningEffort = clean
        userDefaults.set(clean, forKey: "sky.reasoningEffort")
        let label = clean == "none" ? "极速直出" : (clean == "low" ? "轻量思考" : "深度思考")
        showNotice("思考模式：\(label)")
        guard isActive else { return }
        Task { [weak self] in
            try? await self?.sendCurrentSessionUpdate()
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
        guard persistenceEnabled else { return }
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
        userDefaults.set(clamped, forKey: "sky.maxStepsLimit")
        showNotice("单轮上限：\(clamped) 步")
        guard isActive else { return }
        Task { [weak self] in
            try? await self?.sendCurrentSessionUpdate()
        }
    }

    func clearHistory() {
        cancelInFlightTurnTasks()
        finishActiveThinking()
        persistedTurns.removeAll()
        if persistenceEnabled {
            try? FileManager.default.removeItem(at: Self.historyStorageURL)
        }
        saveCheckpoint(nil)
        currentGoalText = ""
        handledBatchIDs.removeAll()
        pendingAutoResumeAfterReconnect = false
        logs.removeAll()
        showNotice("已清空历史对话")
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
            userDefaults.set("", forKey: "sky.captureMicUID")
        }
    }

    func selectMicrophone(uid: String) {
        selectedMicUID = uid
        userDefaults.set(uid, forKey: "sky.captureMicUID")
        showNotice("麦克风：\(selectedMicName)")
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
    private var visionGridSpec: SkyVisionGridSpec = .default
    private var activeDisplayGeometry: SkyDisplayGeometry = SkyDisplayGeometry.mainDisplay(spec: .default)

    private func applyDisplayGeometry(_ geometry: SkyDisplayGeometry) {
        activeDisplayGeometry = geometry
        activeScreenW = geometry.captureWidth
        activeScreenH = geometry.captureHeight
        executor.displayGeometry = geometry
        overlay.updateDisplayGeometry(geometry)
    }

    private func applyVisionGridSpec(_ spec: SkyVisionGridSpec) {
        visionGridSpec = spec
        screenCapture.visionGridSpec = spec
        let refreshed = SkyDisplayGeometry.forDisplay(id: activeDisplayGeometry.displayID, spec: spec)
        applyDisplayGeometry(refreshed)
    }
    private var lastEndpoint: String = "http://127.0.0.1:30000"
    private var voiceName: String = "vivian"
    private var activeAudioResponseID: String = ""
    private var lastTurnDispatchedAt: Date?
    private var permissionPollTask: Task<Void, Never>?
    private var enrollPCMBuffer = Data()
    private static let enrollTargetBytes = 160_000  // 5.0s @ 16 kHz mono PCM16
    private static let voiceprintThreshold = 0.34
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
            intervalSeconds: 0.5,
            maxWidth: nil,
            jpegQuality: 0.78,
            onFrame: { [weak self] frame in
                guard let self else { return }
                // Pause passive background polling while Sky is actively
                // thinking or executing a batch — typed prompts, speech start/stop,
                // and post-action settle already sync the exact freshest frame.
                if self.isBusy {
                    return
                }
                self.sendScreenFrame(frame, passive: true)
            },
            onError: { [weak self] err in
                guard let self else { return }
                self.lastError = err
                if err.localizedCaseInsensitiveContains("screen recording")
                    || err.localizedCaseInsensitiveContains("permission")
                    || err.contains("屏幕录制") {
                    self.hasScreenPermission = false
                } else {
                    self.refreshPermissions()
                }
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
        onResolvedEndpoint: ((String) -> Void)? = nil,
        onResolvedModel: ((String) -> Void)? = nil
    ) {
        teardownSession(preserveCheckpointForReconnect: isReconnect && autoResumeLongTasks)
        lastError = nil
        refreshPermissions()

        let initialSpec = SkyVisionGridSpec.infer(modelName: model)
        self.applyVisionGridSpec(initialSpec)
        self.applyDisplayGeometry(SkyDisplayGeometry.mainDisplay(spec: initialSpec))
        self.lastEndpoint = endpoint
        self.lastModelRequested = model
        self.lastMicEnabledRequested = enableMic
        if !isReconnect {
            self.reconnectAttempts = 0
        }
        self.connectGeneration &+= 1
        let myConnectGen = self.connectGeneration
        self.isActive = true
        self.status = "Discovering server model…"

        permissionPollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_500_000_000)
                guard let self, self.isActive, self.connectGeneration == myConnectGen else { break }
                self.refreshPermissions()
            }
        }

        connectTask = Task { [weak self] in
            guard let self else { return }
            let healthy = await SkyRealtimeWire.discoverHealthyEndpoint(preferred: endpoint)
            guard !Task.isCancelled, self.connectGeneration == myConnectGen, self.isActive else { return }
            guard let healthy else {
                self.lastError = "无法连接推理服务（已自动探测 \(endpoint) 及本地 43500/43510 端口）。请确认网关或 SSH 隧道在线后点击重连。"
                self.status = "未连接"
                self.stop()
                return
            }
            let effectiveEndpoint = healthy.endpoint
            let effectiveModel = healthy.model
            self.lastEndpoint = effectiveEndpoint
            UserDefaults.standard.set(effectiveEndpoint, forKey: "endpoint")
            UserDefaults.standard.set(effectiveModel, forKey: "model")
            onResolvedEndpoint?(effectiveEndpoint)

            let negotiatedGrid = healthy.visionGrid ?? SkyVisionGridSpec.infer(modelName: effectiveModel)
            self.applyVisionGridSpec(negotiatedGrid)
            self.applyDisplayGeometry(SkyDisplayGeometry.mainDisplay(spec: negotiatedGrid))
            self.resolvedModelName = effectiveModel
            onResolvedModel?(effectiveModel)

            guard let wsURL = SkyRealtimeWire.buildWebSocketURL(
                baseEndpoint: effectiveEndpoint,
                model: effectiveModel
            ) else {
                self.lastError = "Invalid realtime endpoint URL: \(effectiveEndpoint)"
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

            self.receiveTask = Task { [weak self] in
                await self?.runReceiveLoop(connectGen: myConnectGen)
            }

            do {
                try await self.sendCurrentSessionUpdate(includeHistory: true)
                guard !Task.isCancelled, self.connectGeneration == myConnectGen, self.isActive else { return }
                self.showNotice("已连接 \(effectiveModel)")
                self.overlay.show()
                self.humanGuard.start { [weak self] reason in
                    self?.triggerHumanInterrupt(reason: reason)
                }
                self.status = "Watching screen · Ready"
                self.startScreenWatcher()
                if enableMic {
                    self.setMicEnabled(true)
                }
            } catch {
                guard !Task.isCancelled, self.connectGeneration == myConnectGen else { return }
                self.lastError = "实时通道连接失败（\(wsURL.absoluteString)）：\(error.localizedDescription)"
                self.stop()
            }
        }
    }

    func stop() {
        teardownSession(preserveCheckpointForReconnect: false)
    }

    private func teardownSession(preserveCheckpointForReconnect: Bool) {
        connectGeneration &+= 1
        connectTask?.cancel()
        connectTask = nil
        cancelInFlightTurnTasks()
        finishActiveThinking()
        permissionPollTask?.cancel()
        permissionPollTask = nil
        hearingDecayTask?.cancel()
        hearingDecayTask = nil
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
        isUserSpeaking = false
        isHearingSound = false
        livePartialCaption = ""
        isEnrollingVoiceprint = false
        voiceprintProgress = 0.0
        enrollPCMBuffer.removeAll(keepingCapacity: false)
        pendingGuardian = nil
        activeAssistantLogID = nil
        activeAssistantResponseID = nil
        assistantBubbleByResponseID.removeAll()
        cancelledResponseIDs.removeAll()
        handledBatchIDs.removeAll()
        latestPreviewImage = nil
        if !preserveCheckpointForReconnect {
            pendingAutoResumeAfterReconnect = false
            saveCheckpoint(nil)
        }
        status = "Idle"
    }

    func setVoiceReplyEnabled(_ enabled: Bool) {
        isVoiceReplyEnabled = enabled
        if !enabled {
            audioPlayer.stop()
            activeAudioResponseID = ""
            if status == "Speaking…" {
                status = "Live · Watching screen"
                syncOverlay()
            }
        }
        guard isActive else { return }
        Task { [weak self] in
            try? await self?.sendCurrentSessionUpdate()
        }
    }

    static func parseGuardianDecision(_ text: String) -> Bool? {
        let cleaned = text
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "。！？!?.，, "))
            .lowercased()
        guard !cleaned.isEmpty else { return nil }
        let denyWords = [
            "拒绝", "取消", "不要", "不行", "不同意", "不允许", "不批准",
            "停", "停止", "算了", "别", "deny", "reject", "no", "cancel", "stop",
        ]
        if denyWords.contains(where: { cleaned == $0 || cleaned.hasPrefix($0) || cleaned.contains("不要") || cleaned.contains("拒绝") || cleaned.contains("取消") }) {
            return false
        }
        let approveWords = [
            "允许", "批准", "同意", "确认", "执行", "可以", "好的", "好",
            "继续", "放行", "没问题", "行", "嗯", "allow", "approve", "yes", "ok", "confirm",
        ]
        if approveWords.contains(where: { cleaned == $0 || cleaned.hasPrefix($0) || cleaned.contains("允许") || cleaned.contains("同意") || cleaned.contains("批准") || cleaned.contains("确认") }) {
            return true
        }
        return nil
    }

    func sendTypedPrompt() {
        let trimmed = draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, isActive else { return }
        draftPrompt = ""

        if pendingGuardian != nil {
            if let decision = Self.parseGuardianDecision(trimmed) {
                appendLog(.user, trimmed)
                respondToGuardian(allow: decision)
                return
            }
            respondToGuardian(allow: false)
        }

        if isBusy {
            if Self.isExplicitStopCommand(trimmed) {
                triggerHumanInterrupt(reason: "typed_stop")
                return
            }
            // True full-duplex mid-task steering: keep current execution/thinking
            // running untouched and fold the new prompt into the next step.
            appendLog(.user, trimmed)
            savePersistedTurn(role: "user", content: trimmed)
            showNotice("已融入下一步")
            overlay.pulseLiveInputNotice("已融入下一步")
            let connectGen = self.connectGeneration
            Task { [weak self] in
                guard let self, self.connectGeneration == connectGen, self.isActive else { return }
                do {
                    let payload = try SkyRealtimeWire.encodeJSON([
                        "type": "input_text",
                        "text": trimmed,
                    ])
                    try await self.sendText(payload)
                } catch {
                    self.lastError = "发送指令失败：\(error.localizedDescription)"
                    self.appendLog(.guardian, "发送指令失败：\(error.localizedDescription)")
                }
            }
            return
        }

        cancelInFlightTurnTasks()
        finishActiveThinking()
        executor.abortCurrentBatch()
        humanGuard.setAgentExecuting(false)
        isExecutingActions = false
        pendingAutoResumeAfterReconnect = false
        saveCheckpoint(nil)
        currentGoalText = trimmed
        appendLog(.user, trimmed)
        savePersistedTurn(role: "user", content: trimmed)
        activeAssistantLogID = nil
        let gen = self.turnGeneration
        Task { [weak self] in
            guard let self, self.turnGeneration == gen, self.isActive else { return }
            // Capture and synchronously await sending one fresh frame BEFORE
            // sending input_text so the server NEVER races against stale screen KV!
            if self.hasScreenPermission,
               let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false) {
                guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }
                await self.sendScreenFrameNow(fresh)
            }
            guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }
            do {
                let payload = try SkyRealtimeWire.encodeJSON([
                    "type": "input_text",
                    "text": trimmed,
                ])
                try await self.sendText(payload)
                if self.turnGeneration == gen {
                    self.status = "Thinking…"
                    self.syncOverlay()
                }
            } catch {
                self.lastError = "发送指令失败：\(error.localizedDescription)"
                self.status = "发送失败"
                self.appendLog(.guardian, "发送指令失败：\(error.localizedDescription)")
            }
        }
    }

    func respondToGuardian(allow: Bool) {
        guard let pending = pendingGuardian else { return }
        pendingGuardian = nil
        if !allow {
            saveCheckpoint(nil)
        }
        appendLog(.guardian, allow ? "已批准：\(pending.reason)" : "已拒绝：\(pending.reason)")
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
                self.appendLog(.guardian, "发送指令失败：\(error.localizedDescription)")
            }
        }
    }

    func triggerHumanInterrupt(reason: String) {
        guard isActive else { return }
        let wasBusy = isBusy || pendingGuardian != nil || isEnrollingVoiceprint
        if (reason == "double_esc" || reason == "double_escape") && !wasBusy {
            stop()
            showNotice("已停止 Sky")
            return
        }
        cancelInFlightTurnTasks()
        finishActiveThinking()
        hearingDecayTask?.cancel()
        hearingDecayTask = nil
        audioPlayer.stop()
        activeAudioResponseID = ""
        if let activeResp = activeAssistantResponseID, !activeResp.isEmpty {
            cancelledResponseIDs.insert(activeResp)
        }
        activeAssistantLogID = nil
        activeAssistantResponseID = nil
        executor.abortCurrentBatch()
        humanGuard.setAgentExecuting(false)
        isExecutingActions = false
        isUserSpeaking = false
        isHearingSound = false
        livePartialCaption = ""
        isEnrollingVoiceprint = false
        voiceprintProgress = 0.0
        enrollPCMBuffer.removeAll(keepingCapacity: false)
        pendingGuardian = nil
        pendingAutoResumeAfterReconnect = false
        saveCheckpoint(nil)
        status = "已停止"
        showNotice("已停止任务")
        syncOverlay()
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
            showNotice("麦克风已静音")
            syncOverlay()
            return
        }
        guard isActive else { return }
        startMicrophone()
        if isMicEnabled {
            showNotice("麦克风已开启")
        }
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
        applyDisplayGeometry(frame.geometry)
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

    private func runReceiveLoop(connectGen: UInt64) async {
        while !Task.isCancelled, self.connectGeneration == connectGen, let wsTask {
            do {
                let message = try await wsTask.receive()
                guard !Task.isCancelled, self.connectGeneration == connectGen else { break }
                switch message {
                case .string(let text):
                    handleServerJSON(text)
                case .data(let data):
                    handleServerJSON(String(decoding: data, as: UTF8.self))
                @unknown default:
                    break
                }
            } catch {
                if !Task.isCancelled && self.connectGeneration == connectGen && isActive {
                    let msg = "连接断开：\(error.localizedDescription)"
                    lastError = msg
                    isExecutingActions = false
                    finishActiveThinking()
                    if reconnectAttempts < 5 {
                        reconnectAttempts += 1
                        let attempt = reconnectAttempts
                        let hadActiveTask = (activeCheckpoint?.active == true)
                        pendingAutoResumeAfterReconnect = hadActiveTask && autoResumeLongTasks
                        status = "Reconnecting (\(attempt)/5)…"
                        showNotice("连接断开，正在重连 (\(attempt)/5)…")
                        let ep = lastEndpoint
                        let mdl = resolvedModelName.isEmpty ? lastModelRequested : resolvedModelName
                        let mic = isMicEnabled || lastMicEnabledRequested
                        try? await Task.sleep(nanoseconds: 2_000_000_000)
                        if !Task.isCancelled && self.connectGeneration == connectGen && isActive {
                            start(endpoint: ep, model: mdl, enableMic: mic, isReconnect: true)
                        }
                    } else {
                        status = "Disconnected"
                        isActive = false
                        saveCheckpoint(nil)
                        pendingAutoResumeAfterReconnect = false
                        appendLog(.guardian, msg)
                    }
                }
                break
            }
        }
    }

    func handleServerJSON(_ text: String) {
        guard let data = text.data(using: .utf8),
              let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let type = root["type"] as? String else {
            return
        }

        switch type {
        case "transcription_session.updated":
            reconnectAttempts = 0
            if let sess = root["session"] as? [String: Any],
               let cu = sess["computer_use"] as? [String: Any],
               let vgDict = cu["vision_grid"] as? [String: Any],
               let parsedGrid = SkyVisionGridSpec.parse(from: vgDict),
               parsedGrid != visionGridSpec {
                applyVisionGridSpec(parsedGrid)
            }
            status = "Live · Watching screen"
            autoEnrollSavedVoiceprintIfPresent()
            if pendingAutoResumeAfterReconnect, autoResumeLongTasks,
               let ck = activeCheckpoint, ck.active, !ck.goal.isEmpty {
                pendingAutoResumeAfterReconnect = false
                showNotice("已重连，自动续跑原任务")
                let gen = self.turnGeneration
                autoResumeTask?.cancel()
                autoResumeTask = Task { [weak self] in
                    guard let self, self.isActive, self.autoResumeLongTasks, self.turnGeneration == gen else { return }
                    try? await Task.sleep(nanoseconds: 800_000_000)
                    guard !Task.isCancelled, self.isActive, self.autoResumeLongTasks, self.turnGeneration == gen else { return }
                    if self.hasScreenPermission,
                       let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false) {
                        guard !Task.isCancelled, self.isActive, self.autoResumeLongTasks, self.turnGeneration == gen else { return }
                        await self.sendScreenFrameNow(fresh, passive: false)
                    }
                    guard !Task.isCancelled, self.isActive, self.autoResumeLongTasks, self.turnGeneration == gen else { return }
                    let resumePrompt = "[断点自动恢复] 网络重连已恢复上下文（已完成约 \(ck.totalSteps) 步）。请看最新屏幕，继续推进原目标：「\(ck.goal)」，直到完整达成再调用 finish_task。"
                    if let msg = try? SkyRealtimeWire.encodeJSON(["type": "input_text", "text": resumePrompt]) {
                        try? await self.sendText(msg)
                    }
                }
            } else {
                pendingAutoResumeAfterReconnect = false
            }

        case "speaker.enrolled":
            voiceprintEnrolled = true
            isEnrollingVoiceprint = false
            voiceprintProgress = 1.0
            let backend = (root["backend"] as? String) ?? "campplus"
            voiceprintBackend = backend.uppercased()
            status = "Live · Watching screen"
            showNotice("声纹已锁定 (\(voiceprintBackend))")
            syncOverlay()

        case "speaker.cleared":
            voiceprintEnrolled = false
            isEnrollingVoiceprint = false
            voiceprintProgress = 0.0
            status = "Live · Watching screen"
            showNotice("声纹锁已清除")
            syncOverlay()

        case "speaker.enroll_failed":
            isEnrollingVoiceprint = false
            voiceprintProgress = 0.0
            let err = (root["error"] as? String) ?? "enrollment failed"
            lastError = "声纹录入失败：\(err)"
            showNotice("声纹录入失败，请靠近麦克风重试")
            syncOverlay()

        case "input_audio_buffer.speaker_rejected", "speaker.rejected":
            bystanderBlockedCount += 1
            showNotice("已过滤旁人语音 (#\(bystanderBlockedCount))")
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
            let segText = ((root["text"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let isFinal = (root["is_final"] as? Bool) ?? false
            if !segText.isEmpty {
                if !isFinal {
                    livePartialCaption = segText
                    if !isHearingSound {
                        isHearingSound = true
                        if !isUserSpeaking {
                            scheduleHearingDecay()
                        }
                    }
                } else {
                    livePartialCaption = ""
                    isUserSpeaking = false
                    if !isMicEnabled || micLevel <= 0.045 {
                        isHearingSound = false
                        hearingDecayTask?.cancel()
                        hearingDecayTask = nil
                    } else {
                        scheduleHearingDecay()
                    }
                    if !isBusy {
                        autoResumeTask?.cancel()
                        autoResumeTask = nil
                        pendingAutoResumeAfterReconnect = false
                        saveCheckpoint(nil)
                        currentGoalText = segText
                        activeAssistantLogID = nil
                    }
                    appendLog(.user, segText)
                    savePersistedTurn(role: "user", content: segText)
                    if pendingGuardian != nil, let decision = Self.parseGuardianDecision(segText) {
                        respondToGuardian(allow: decision)
                        syncOverlay()
                        return
                    }
                    if !isBusy {
                        status = "Thinking…"
                    }
                }
                syncOverlay()
            }

        case "response.thinking.delta":
            let delta = (root["delta"] as? String) ?? (root["text"] as? String) ?? ""
            guard !delta.isEmpty else { return }
            let respID = (root["response_id"] as? String) ?? ""
            if !respID.isEmpty && cancelledResponseIDs.contains(respID) {
                return
            }
            if !respID.isEmpty,
               let bubbleID = assistantBubbleByResponseID[respID],
               let idx = logs.firstIndex(where: { $0.id == bubbleID }) {
                logs[idx].thinking += delta
                logs[idx].isThinkingActive = true
                activeThinkingPreview = Self.makeThinkingPreview(logs[idx].thinking)
            } else if respID.isEmpty,
                      let id = activeAssistantLogID,
                      let idx = logs.firstIndex(where: { $0.id == id }) {
                logs[idx].thinking += delta
                logs[idx].isThinkingActive = true
                activeThinkingPreview = Self.makeThinkingPreview(logs[idx].thinking)
            } else {
                let entry = SkyLogEntry(role: .assistant, text: "", thinking: delta, isThinkingActive: true)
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
                if logs.count > 120 {
                    logs.removeFirst(logs.count - 120)
                }
                activeThinkingPreview = Self.makeThinkingPreview(delta)
            }
            isThinking = true
            if !isExecutingActions {
                status = "Thinking…"
            }
            syncOverlay()

        case "response.text.delta":
            let delta = (root["text"] as? String) ?? ""
            guard !delta.isEmpty else { return }
            let respID = (root["response_id"] as? String) ?? ""
            if !respID.isEmpty && cancelledResponseIDs.contains(respID) {
                return
            }
            finishActiveThinking(responseID: respID)
            if !respID.isEmpty,
               let bubbleID = assistantBubbleByResponseID[respID],
               let idx = logs.firstIndex(where: { $0.id == bubbleID }) {
                logs[idx].text += delta
                logs[idx].isThinkingActive = false
            } else if respID.isEmpty,
                      let id = activeAssistantLogID,
                      let idx = logs.firstIndex(where: { $0.id == id }) {
                logs[idx].text += delta
                logs[idx].isThinkingActive = false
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
                if logs.count > 120 {
                    logs.removeFirst(logs.count - 120)
                }
            }
            syncOverlay()

        case "response.completed":
            let respID = (root["response_id"] as? String) ?? ""
            finishActiveThinking(responseID: respID)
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
                saveCheckpoint(nil)
                status = "Live · Watching screen"
            }
            syncOverlay()

        case "computer.safety.started":
            finishActiveThinking()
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
            appendLog(.guardian, "需要确认：\(reason)（可点击或直接语音说「允许」/「取消」）")
            syncOverlay()
            NSApp.activate(ignoringOtherApps: false)

        case "computer.safety.finished":
            let outcome = (root["outcome"] as? String) ?? ""
            let source = (root["source"] as? String) ?? ""
            pendingGuardian = nil
            if outcome == "allowed" {
                if source == "voice" {
                    appendLog(.guardian, "已通过语音允许执行")
                }
                status = "Live · Executing approved action"
            } else {
                saveCheckpoint(nil)
                status = "Action \(outcome)"
            }
            syncOverlay()

        case "computer.action.cancel":
            let mode = (root["mode"] as? String) ?? "explicit"
            let channel = (root["channel"] as? String) ?? "motor"
            let targetBatchID = (root["target_batch_id"] as? String) ?? ""
            let batchIDs = (root["batch_ids"] as? [String]) ?? []
            if let ep = (root["action_epoch"] as? NSNumber)?.uint64Value, ep > latestActionEpoch {
                latestActionEpoch = ep
            }
            var targets = Set(batchIDs)
            if !targetBatchID.isEmpty { targets.insert(targetBatchID) }
            let cancelAll = (channel == "all")
            let cancelMotor = cancelAll || channel == "motor" || (!activeMotorBatchID.isEmpty && targets.contains(activeMotorBatchID))
            if cancelMotor {
                activeBatchTask?.cancel()
                activeBatchTask = nil
                executor.abortCurrentBatch()
                humanGuard.setAgentExecuting(false)
                isExecutingActions = false
                activeMotorBatchID = ""
            }
            if cancelAll || channel == "io" {
                for (_, t) in inFlightAsyncTasks { t.cancel() }
                inFlightAsyncTasks.removeAll()
            } else if !targets.isEmpty {
                for bid in targets {
                    inFlightAsyncTasks[bid]?.cancel()
                    inFlightAsyncTasks.removeValue(forKey: bid)
                }
            }
            inFlightAsyncCount = inFlightAsyncTasks.count
            if mode == "explicit" {
                let reason = (root["reason"] as? String) ?? "model_cancelled"
                showNotice("已取消过期动作（\(reason)）")
            } else if mode == "speculative_rollback" {
                showNotice("同模型校验已自动纠偏")
            }
            syncOverlay()

        case "computer.thought_steered":
            status = "Steering thought..."
            showNotice("已即时转向思考")
            syncOverlay()

        case "computer.speculative.verified":
            let verdict = (root["verdict"] as? String) ?? ""
            if verdict == "rolled_back" {
                appendLog(.system, "同模型双分支校验：已回滚并替换快分支动作")
            }

        case "computer.commands":
            let batchID = (root["batch_id"] as? String) ?? ""
            let actionEpoch = (root["action_epoch"] as? NSNumber)?.uint64Value ?? 0
            let channel = (root["channel"] as? String) ?? "motor"
            if actionEpoch > 0 {
                if channel == "motor" && actionEpoch < latestActionEpoch {
                    // Stale motor command superseded by a newer epoch -> drop cleanly!
                    return
                }
                if actionEpoch > latestActionEpoch {
                    latestActionEpoch = actionEpoch
                }
            }
            if !batchID.isEmpty {
                if handledBatchIDs.contains(batchID) {
                    return
                }
                if handledBatchIDs.count > 256 {
                    handledBatchIDs.removeAll()
                }
                handledBatchIDs.insert(batchID)
            }
            let rawCmds = (root["commands"] as? [[String: Any]]) ?? []
            let parsed = rawCmds.compactMap { SkyParsedCommand.parse(from: $0) }
            guard !parsed.isEmpty else { return }
            finishActiveThinking()
            let hasDone = (root["has_done"] as? Bool) ?? parsed.contains { $0.kind == "done" }
            if hasDone {
                saveCheckpoint(nil)
            } else if var ck = activeCheckpoint {
                ck.totalSteps += 1
                saveCheckpoint(ck)
            } else {
                let goal = !currentGoalText.isEmpty
                    ? currentGoalText
                    : ((root["goal"] as? String) ?? "")
                if !goal.isEmpty {
                    saveCheckpoint(ActiveTaskCheckpoint(goal: goal, totalSteps: 1, active: true))
                }
            }
            if !parsed.allSatisfy({ $0.kind == "done" }) {
                let summary = Self.compactCommandSummary(parsed)
                appendLog(.action, summary)
            }
            runCommandBatch(batchID: batchID, commands: parsed)

        case "input_audio_buffer.speech_started":
            let nonInterrupting = (root["non_interrupting"] as? Bool) ?? false
            isUserSpeaking = true
            hearingDecayTask?.cancel()
            hearingDecayTask = nil
            isHearingSound = true
            if !nonInterrupting {
                audioPlayer.stop()
                activeAudioResponseID = ""
                let wasThinkingOrActing =
                    self.isBusy ||
                    self.autoResumeTask != nil
                if wasThinkingOrActing {
                    cancelInFlightTurnTasks()
                    finishActiveThinking()
                    executor.abortCurrentBatch()
                    humanGuard.setAgentExecuting(false)
                    isExecutingActions = false
                    pendingAutoResumeAfterReconnect = false
                }
                status = "Listening…"
                // Sync the exact current screen immediately on speech onset
                // (bypassing the passive cooldown so recent tab/window switches
                // are NEVER missed by voice commands!).
                if hasScreenPermission && !wasThinkingOrActing {
                    Task { [weak self] in
                        guard let self, self.isActive else { return }
                        if let fresh = try? await self.screenCapture.captureSingleFrame(
                            skipIfUnchanged: true,
                            ignoreCooldown: true
                        ) {
                            await self.sendScreenFrameNow(fresh, passive: true)
                        }
                    }
                }
            }
            syncOverlay()

        case "computer.live_input_queued":
            let text = ((root["text"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let notice = text.isEmpty ? "已融入下一步" : "已融入：\(String(text.prefix(16)))"
            showNotice(notice)
            if isActive {
                overlay.pulseLiveInputNotice(notice)
            }

        case "input_audio_buffer.speech_stopped":
            isUserSpeaking = false
            scheduleHearingDecay()
            // Capture a guaranteed fresh frame right at speech end (~18 ms)
            // while FireRedASR2-LLM transcribes (~110-150 ms) so the VLM turn
            // ALWAYS sees the exact post-utterance screen (not a 3s-old frame)!
            if hasScreenPermission && !isExecutingActions {
                Task { [weak self] in
                    guard let self, self.isActive, !self.isExecutingActions else { return }
                    if let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false) {
                        await self.sendScreenFrameNow(fresh, passive: true)
                    }
                }
            }
            syncOverlay()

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
            if status == "Speaking…" && !isExecutingActions && !isThinking && pendingGuardian == nil {
                status = "Live · Watching screen"
                syncOverlay()
            }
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
            finishActiveThinking(responseID: respID)
            autoResumeTask?.cancel()
            autoResumeTask = nil
            audioPlayer.stop()
            activeAudioResponseID = ""
            activeAssistantLogID = nil
            activeAssistantResponseID = nil
            if status != "已停止" {
                status = "Interrupted · Listening"
            }
            syncOverlay()

        case "computer.interrupted":
            cancelInFlightTurnTasks()
            finishActiveThinking()
            hearingDecayTask?.cancel()
            hearingDecayTask = nil
            audioPlayer.stop()
            activeAudioResponseID = ""
            executor.abortCurrentBatch()
            isExecutingActions = false
            isUserSpeaking = false
            isHearingSound = false
            livePartialCaption = ""
            humanGuard.setAgentExecuting(false)
            pendingGuardian = nil
            pendingAutoResumeAfterReconnect = false
            saveCheckpoint(nil)
            status = "已停止"
            syncOverlay()

        case "computer.step_limit_reached":
            finishActiveThinking()
            let reason = (root["reason"] as? String) ?? "step_limit"
            let steps = (root["steps"] as? NSNumber)?.intValue ?? 0
            let goal = (root["goal"] as? String) ?? (activeCheckpoint?.goal ?? currentGoalText)
            status = "Live · Watching screen"
            if reason == "duplicate_action_loop_guard" {
                autoResumeTask?.cancel()
                autoResumeTask = nil
                saveCheckpoint(nil)
                appendLog(.guardian, "已停止重复动作循环（第 \(steps) 步），请指示下一步操作。")
            } else if autoResumeLongTasks && isActive && !goal.isEmpty {
                let totalSoFar = max(steps, activeCheckpoint?.totalSteps ?? steps)
                saveCheckpoint(ActiveTaskCheckpoint(goal: goal, totalSteps: totalSoFar, active: true))
                showNotice("已完成 \(totalSoFar) 步，自动续跑下一轮…")
                status = "自动续跑中…"
                let gen = self.turnGeneration
                autoResumeTask?.cancel()
                autoResumeTask = Task { [weak self] in
                    guard let self, self.isActive, self.autoResumeLongTasks, self.turnGeneration == gen else { return }
                    try? await Task.sleep(nanoseconds: 1_000_000_000)
                    guard !Task.isCancelled, self.isActive, self.autoResumeLongTasks, self.turnGeneration == gen else { return }
                    if self.hasScreenPermission,
                       let fresh = try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false) {
                        guard !Task.isCancelled, self.isActive, self.autoResumeLongTasks, self.turnGeneration == gen else { return }
                        await self.sendScreenFrameNow(fresh, passive: false)
                    }
                    guard !Task.isCancelled, self.isActive, self.autoResumeLongTasks, self.turnGeneration == gen else { return }
                    if let msg = try? SkyRealtimeWire.encodeJSON(["type": "input_text", "text": "继续"]) {
                        try? await self.sendText(msg)
                    }
                }
            } else {
                saveCheckpoint(nil)
                showNotice("已达单轮 \(steps) 步上限，说「继续」可接着执行")
            }
            syncOverlay()

        case "computer.status":
            let phase = (root["phase"] as? String) ?? ""
            let detail = (root["detail"] as? String) ?? ""
            if phase == "async_tool_completed" || phase == "async_tool_cancelled" {
                if let srvInFlight = (root["in_flight_count"] as? NSNumber)?.intValue {
                    inFlightAsyncCount = max(srvInFlight, inFlightAsyncTasks.count)
                }
            } else if phase == "retrying_error" || phase == "nudging_parse_error" || phase == "nudging_stall" {
                status = "自动重试中…"
                if !detail.isEmpty { showNotice(detail) }
            } else if phase == "no_pixel_change" {
                status = "重新校准中…"
                if !detail.isEmpty { showNotice(detail) }
            } else if phase == "stopped_after_retries" || phase == "visual_error" || phase == "safety_blocked" {
                finishActiveThinking()
                isExecutingActions = false
                saveCheckpoint(nil)
                status = "Live · Watching screen"
                if !detail.isEmpty { appendLog(.guardian, detail) }
            } else if !detail.isEmpty {
                showNotice(detail)
            }
            syncOverlay()

        case "error", "response.failed":
            finishActiveThinking()
            autoResumeTask?.cancel()
            autoResumeTask = nil
            let msg = SkyRealtimeWire.extractServerErrorMessage(from: root)
            lastError = msg
            isExecutingActions = false
            humanGuard.setAgentExecuting(false)
            saveCheckpoint(nil)
            status = "Error · Ready"
            appendLog(.guardian, msg)
            syncOverlay()

        default:
            break
        }
    }

    private func runCommandBatch(batchID: String, commands: [SkyParsedCommand]) {
        if let dispatched = lastTurnDispatchedAt {
            let ms = max(1, Int(Date().timeIntervalSince(dispatched) * 1000.0))
            overlay.updateStepLatency(ms: ms)
            lastTurnDispatchedAt = nil
        }
        activeBatchTask?.cancel()
        activeBatchTask = nil
        activeMotorBatchID = batchID
        isExecutingActions = true
        humanGuard.setAgentExecuting(true)
        status = "Executing (\(commands.count) action\(commands.count == 1 ? "" : "s"))…"
        syncOverlay()

        let gen = self.turnGeneration
        let asyncInfoKinds: Set<String> = ["web_search", "fetch_url", "shell"]
        let isPureAsyncIO = asyncToolsEnabled
            && !batchID.isEmpty
            && !commands.isEmpty
            && commands.allSatisfy { asyncInfoKinds.contains($0.kind) }

        if isPureAsyncIO {
            // True non-blocking full-duplex background execution: ack `status: "running"`
            // immediately so visual streaming, voice steering, and desktop actions stay
            // completely unblocked while the I/O tool finishes in parallel.
            let primaryKind = commands[0].kind
            let runningPayload: [String: Any] = [
                "type": "computer.command.results",
                "batch_id": batchID,
                "status": "running",
                "aborted": false,
                "has_done": false,
                "results": commands.enumerated().map { idx, c -> [String: Any] in
                    ["index": idx, "kind": c.kind, "ok": true, "status": "running"]
                },
            ]
            self.isExecutingActions = false
            self.humanGuard.setAgentExecuting(false)
            let bgTask = Task { [weak self] in
                guard let self else { return }
                if let ackJSON = try? SkyRealtimeWire.encodeJSON(runningPayload) {
                    try? await self.sendText(ackJSON)
                }
                let outcome = await self.executor.executeBatch(commands, overlay: self.overlay)
                self.inFlightAsyncTasks.removeValue(forKey: batchID)
                self.inFlightAsyncCount = self.inFlightAsyncTasks.count
                guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }

                let allOK = outcome.results.allSatisfy { $0.ok } && !outcome.aborted
                let combinedOut = outcome.results
                    .compactMap { $0.output }
                    .filter { !$0.isEmpty }
                    .joined(separator: "\n")
                let combinedErr = outcome.results
                    .compactMap { $0.error }
                    .filter { !$0.isEmpty }
                    .joined(separator: "; ")
                for r in outcome.results {
                    if let err = r.error, !err.isEmpty {
                        self.appendLog(.action, "[\(r.kind) ✗] \(err)")
                    } else if let out = r.output, !out.isEmpty {
                        self.appendLog(.action, "[\(r.kind) ✓] \(String(out.prefix(240)))")
                    }
                }
                let freshFrame: SkyScreenFrame? = self.hasScreenPermission
                    ? (try? await self.screenCapture.captureSingleFrame(skipIfUnchanged: false))
                    : nil
                guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }
                if let asyncMsg = try? SkyRealtimeWire.encodeAsyncToolResult(
                    batchID: batchID,
                    kind: primaryKind,
                    ok: allOK,
                    summary: "\(primaryKind) finished",
                    output: combinedOut,
                    error: combinedErr,
                    triggerTurn: !self.isExecutingActions || !allOK,
                    frame: freshFrame
                ) {
                    try? await self.sendText(asyncMsg)
                    self.lastTurnDispatchedAt = Date()
                    self.status = "Live · Observing result…"
                    self.syncOverlay()
                }
            }
            inFlightAsyncTasks[batchID] = bgTask
            inFlightAsyncCount = inFlightAsyncTasks.count
            syncOverlay()
            return
        }

        activeBatchTask = Task { [weak self] in
            guard let self else { return }
            let zoomCmd = commands.last { $0.kind == "zoom_region" }
            let touchesDesktop = commands.contains {
                $0.kind != "web_search" && $0.kind != "fetch_url" &&
                $0.kind != "shell" && $0.kind != "done" && $0.kind != "zoom_region"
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
            guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else {
                self.humanGuard.setAgentExecuting(false)
                self.isExecutingActions = false
                return
            }

            let outcome = await self.executor.executeBatch(commands, overlay: self.overlay)
            self.humanGuard.setAgentExecuting(false)
            self.isExecutingActions = false
            guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }

            let infoKinds: Set<String> = ["web_search", "fetch_url", "shell"]
            for r in outcome.results {
                if r.kind == "done", let summary = r.output, !summary.isEmpty {
                    let trimmed = summary.trimmingCharacters(in: .whitespacesAndNewlines)
                    let lastAsst = self.logs.last(where: { $0.role == .assistant })?
                        .text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if lastAsst != trimmed {
                        self.appendLog(.assistant, summary)
                    }
                    self.savePersistedTurn(role: "assistant", content: summary)
                } else if let err = r.error, !err.isEmpty {
                    self.appendLog(.action, "[\(r.kind) ✗] \(err)")
                } else if infoKinds.contains(r.kind), let out = r.output, !out.isEmpty {
                    let preview = String(out.prefix(240))
                    self.appendLog(.action, "[\(r.kind) ✓] \(preview)")
                }
            }

            if outcome.aborted {
                self.status = "Paused (user control)"
                self.saveCheckpoint(nil)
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
                guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }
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
                for cmd in commands.reversed() {
                    if (cmd.kind == "click" || cmd.kind == "double_click" || cmd.kind == "right_click"),
                       let x = cmd.x, let y = cmd.y {
                        return self.activeDisplayGeometry.clampModelPoint(x: x, y: y)
                    }
                }
                return nil
            }()

            let postFrame: SkyScreenFrame?
            let visualDiff: SkyActionVisualDiff?
            var zoomOutputOverride: String? = nil
            var isZoomCropFrame = false
            if let zc = zoomCmd, !touchesDesktop, let zx = zc.x, let zy = zc.y,
               let zRes = await self.screenCapture.captureFreshZoomRegionFrame(cx: zx, cy: zy, radius: zc.radius ?? 84.0) {
                postFrame = zRes.frame
                visualDiff = nil
                zoomOutputOverride = zRes.summary
                isZoomCropFrame = true
            } else if touchesDesktop && self.hasScreenPermission {
                let settleProfile = Self.classifyPostActionSettle(commands)
                let res = await self.screenCapture.captureSettledFrameAfterAction(
                    launchedAppOrURL: launchedAppOrURL,
                    settleProfile: settleProfile,
                    baseline: preBaseline,
                    lastClickPoint: lastClickPoint
                )
                postFrame = res.frame
                visualDiff = res.diff
            } else {
                postFrame = nil
                visualDiff = nil
            }
            guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }

            if let vd = visualDiff, !vd.screenChanged && !outcome.hasDone {
                self.showNotice("屏幕无变化，重新校准焦点…")
            }

            var payload: [String: Any] = [
                "type": "computer.command.results",
                "batch_id": batchID,
                "aborted": outcome.aborted,
                "has_done": outcome.hasDone,
                "results": outcome.results.map { r -> [String: Any] in
                    var d: [String: Any] = ["index": r.index, "kind": r.kind, "ok": r.ok]
                    if r.kind == "zoom_region", let zOut = zoomOutputOverride {
                        d["output"] = zOut
                    } else if let out = r.output, !out.isEmpty {
                        d["output"] = out
                    }
                    if let err = r.error { d["error"] = err }
                    return d
                },
            ]
            if isZoomCropFrame {
                payload["is_zoom_crop"] = true
            }
            if let vd = visualDiff {
                payload["screen_changed"] = vd.screenChanged
                payload["changed_cells"] = vd.changedCells
                payload["changed_tiles"] = vd.changedTiles
                payload["pixel_diff_mad"] = (vd.globalMAD * 100.0).rounded() / 100.0
                payload["front_app_changed"] = vd.frontAppChanged
                payload["window_title_changed"] = vd.windowTitleChanged
            }
            if let f = postFrame {
                self.applyDisplayGeometry(f.geometry)
                if !isZoomCropFrame, let img = NSImage(data: f.jpegData) {
                    self.latestPreviewImage = img
                }
                let safeJPEG = SkyRealtimeWire.shrinkJPEGIfNeeded(f.jpegData)
                payload["image"] = "data:image/jpeg;base64," + safeJPEG.base64EncodedString()
                payload["width"] = f.modelWidth
                payload["height"] = f.modelHeight
                payload["logical_width"] = f.logicalWidth
                payload["logical_height"] = f.logicalHeight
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
            guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }
            do {
                let json = try SkyRealtimeWire.encodeJSON(payload)
                do {
                    guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }
                    try await self.sendText(json)
                } catch {
                    // Transient WebSocket write failure: retry once after 150 ms
                    // before surfacing explicit error to the user (never silent hang!).
                    try? await Task.sleep(nanoseconds: 150_000_000)
                    guard !Task.isCancelled, self.turnGeneration == gen, self.isActive else { return }
                    try await self.sendText(json)
                }
                guard !Task.isCancelled, self.turnGeneration == gen else { return }
                self.lastTurnDispatchedAt = outcome.hasDone ? nil : Date()
                self.status = outcome.hasDone ? "Live · Done" : "Live · Observing result…"
                self.syncOverlay()
            } catch {
                guard !Task.isCancelled, self.turnGeneration == gen else { return }
                let errMsg = "指令结果回传失败：\(error.localizedDescription)"
                self.lastError = errMsg
                self.status = "回传失败"
                self.appendLog(.guardian, errMsg)
            }
        }
    }

    private func syncOverlay() {
        guard isActive else { return }
        overlay.updateBubbles(
            logs,
            status: shortStatusLabel,
            isExecuting: isExecutingActions,
            isThinking: isThinking,
            thinkingPreview: activeThinkingPreview,
            micLevel: micLevel,
            isHearingSound: isHearingSound,
            isUserSpeaking: isUserSpeaking,
            livePartialCaption: livePartialCaption
        )
    }

    private func appendLog(_ role: SkyLogEntry.Role, _ text: String) {
        logs.append(SkyLogEntry(role: role, text: text))
        if logs.count > 120 {
            logs.removeFirst(logs.count - 120)
        }
        syncOverlay()
    }

    static func copyToClipboard(_ text: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
    }

    func diagnosticLogReport(maxEntries: Int = 60) -> String {
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        var lines: [String] = []
        lines.append("=== ummmlx Sky Diagnostic Log ===")
        lines.append("time: \(iso.string(from: Date()))")
        lines.append("endpoint: \(currentEndpoint)")
        lines.append("model: \(resolvedModelName.isEmpty ? "(auto)" : resolvedModelName)")
        lines.append("active: \(isActive) | status: \(status) | busy: \(isBusy)")
        lines.append("permissions: screen=\(hasScreenPermission) accessibility=\(hasAccessibilityPermission)")
        if let err = lastError, !err.isEmpty {
            lines.append("lastError: \(err)")
        }
        if !memoryHUD.compactSummary.isEmpty {
            lines.append("memory: \(memoryHUD.compactSummary)")
        }
        let tail = logs.suffix(max(1, maxEntries))
        if !tail.isEmpty {
            lines.append("--- recent logs (\(tail.count)) ---")
            for entry in tail {
                let ts = iso.string(from: entry.timestamp)
                let body = entry.text.replacingOccurrences(of: "\n", with: "\\n")
                lines.append("[\(ts)] [\(entry.role.rawValue)] \(body)")
            }
        }
        return lines.joined(separator: "\n")
    }

    func handleMicLevel(_ level: Double) {
        micLevel = level
        if isMicEnabled && (isUserSpeaking || level > 0.045) {
            hearingDecayTask?.cancel()
            hearingDecayTask = nil
            if !isHearingSound {
                isHearingSound = true
                syncOverlay()
            } else if isActive {
                overlay.updateAudioLevel(
                    level,
                    isHearingSound: true,
                    isUserSpeaking: isUserSpeaking,
                    livePartialCaption: livePartialCaption
                )
            }
        } else if isHearingSound && !isUserSpeaking && hearingDecayTask == nil {
            scheduleHearingDecay()
        } else if isActive && isHearingSound {
            overlay.updateAudioLevel(
                level,
                isHearingSound: isHearingSound,
                isUserSpeaking: isUserSpeaking,
                livePartialCaption: livePartialCaption
            )
        }
    }

    private func scheduleHearingDecay() {
        hearingDecayTask?.cancel()
        hearingDecayTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 350_000_000)
            guard !Task.isCancelled, let self else { return }
            self.hearingDecayTask = nil
            if !self.isUserSpeaking && (!self.isMicEnabled || self.micLevel <= 0.045) {
                self.isHearingSound = false
                self.syncOverlay()
            }
        }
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
                    self.handleMicLevel(level)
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
        if !isMicEnabled {
            setMicEnabled(true)
        }
    }

    func cancelVoiceprintEnrollment() {
        isEnrollingVoiceprint = false
        voiceprintProgress = 0.0
        enrollPCMBuffer.removeAll(keepingCapacity: false)
        status = "Live · Watching screen"
    }

    func clearVoiceprint() {
        isEnrollingVoiceprint = false
        voiceprintProgress = 0.0
        enrollPCMBuffer.removeAll(keepingCapacity: false)
        try? FileManager.default.removeItem(at: Self.voiceprintStorageURL)
        userDefaults.set(false, forKey: "sky.voiceprintEnabled")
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
        status = "正在绑定 CAM++ 声纹…"
        try? captured.write(to: Self.voiceprintStorageURL, options: .atomic)
        userDefaults.set(true, forKey: "sky.voiceprintEnabled")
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
                    self.showNotice("声纹自检通过")
                } else {
                    self.appendLog(.guardian, "声纹录音较模糊（\(micName) 识别为：「\(heard)」），建议在设置中切换麦克风后重新录制。")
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
        // Opt-in only: never silently load a stale voiceprint from a different mic/day
        // that could chop the owner's own voice chunks in CAM++.
        guard userDefaults.bool(forKey: "sky.voiceprintEnabled"),
              let saved = try? Data(contentsOf: Self.voiceprintStorageURL),
              saved.count >= 12_800 else { return }
        Task { [weak self] in
            guard let self, self.isActive else { return }
            if let msg = try? SkyRealtimeWire.encodeSpeakerEnroll(pcm16Data: saved, threshold: Self.voiceprintThreshold) {
                try? await self.sendText(msg)
            }
        }
    }

    private func stopMicrophone() {
        hearingDecayTask?.cancel()
        hearingDecayTask = nil
        if let cap = micSession {
            cap.stop()
            micSession = nil
        }
        micLevel = 0.0
        isUserSpeaking = false
        isHearingSound = false
        livePartialCaption = ""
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

/// Ultra-clean Apple-native Sky workspace: single 44px top bar, centered
/// conversation stream with collapsible thinking cards & muted tool chips,
/// tiny frosted voice-hearing pill, and floating composer.
struct SkyLivePanelView: View {
    @ObservedObject var sky: SkyLiveController
    var endpoint: Binding<String>? = nil
    var modelName: Binding<String>? = nil
    var appearance: Binding<String>? = nil
    var onReconnect: (() -> Void)? = nil
    var onToggleConnection: (() -> Void)? = nil

    @Environment(\.colorScheme) private var colorScheme
    @State private var showSettingsPopover = false
    @State private var copiedErrorKind: String? = nil
    @FocusState private var composerFocused: Bool

    private var theme: Theme { Theme(dark: colorScheme == .dark) }

    private var visibleLogs: [SkyLogEntry] {
        sky.logs.filter { entry in
            guard entry.role != .system else { return false }
            if entry.role == .assistant {
                let hasText = !entry.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                let hasThinking = !entry.thinking.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                return hasText || hasThinking
            }
            return !entry.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
    }

    private var orbColor: Color {
        if !sky.isActive { return theme.tertiary }
        if sky.isExecutingActions { return .orange }
        if sky.isThinking || sky.status == "Thinking…" || sky.status == "思考中…" { return theme.accent }
        if sky.isUserSpeaking || sky.isHearingSound { return Color(red: 0.18, green: 0.78, blue: 0.54) }
        return theme.accent
    }

    private var showVoiceCaptionPill: Bool {
        !sky.isEnrollingVoiceprint && (sky.isHearingSound || !sky.livePartialCaption.isEmpty)
    }

    var body: some View {
        VStack(spacing: 0) {
            unifiedTopBar
            Divider().overlay(theme.line)
            pinnedPermissionBanner

            ZStack(alignment: .topTrailing) {
                conversationStream
                if sky.showScreenPreview, let preview = sky.latestPreviewImage {
                    floatingScreenPreview(preview)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            pinnedBottomBanners
            composerArea
        }
        .background(theme.background)
        .foregroundStyle(theme.text)
    }

    @ViewBuilder
    private var pinnedBottomBanners: some View {
        VStack(spacing: 8) {
            if let guardian = sky.pendingGuardian {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 6) {
                        Image(systemName: "shield.lefthalf.filled")
                            .foregroundStyle(.orange)
                        Text("高风险操作确认")
                            .font(.system(size: 12.5, weight: .semibold))
                        Spacer()
                        Text("可直接语音说或点击「允许 / 拒绝」")
                            .font(.system(size: 10.5))
                            .foregroundStyle(theme.secondary)
                    }
                    Text(guardian.reason)
                        .font(.system(size: 12.5))
                        .foregroundStyle(theme.text)
                        .textSelection(.enabled)
                    if !guardian.commands.isEmpty {
                        Text(guardian.commands.map(\.raw).joined(separator: "\n"))
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(theme.secondary)
                            .textSelection(.enabled)
                            .lineLimit(6)
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(theme.background)
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    }
                    HStack(spacing: 8) {
                        Button("允许执行") { sky.respondToGuardian(allow: true) }
                            .buttonStyle(.borderedProminent)
                            .tint(.orange)
                            .controlSize(.small)
                        Button("拒绝") { sky.respondToGuardian(allow: false) }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        Spacer()
                    }
                }
                .padding(12)
                .background(Color.orange.opacity(0.11))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(Color.orange.opacity(0.45), lineWidth: 1.2)
                )
            }

            if let err = sky.lastError, !err.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(alignment: .top, spacing: 8) {
                        Image(systemName: "exclamationmark.circle.fill")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.danger)
                            .padding(.top, 2)
                        ScrollView(.vertical, showsIndicators: true) {
                            Text(err)
                                .font(.system(size: 12, design: .monospaced))
                                .foregroundStyle(theme.danger)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .frame(maxHeight: 96)
                        .fixedSize(horizontal: false, vertical: true)
                        Button {
                            sky.lastError = nil
                            copiedErrorKind = nil
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(theme.danger.opacity(0.75))
                        }
                        .buttonStyle(.plain)
                        .help("关闭错误提示")
                    }
                    HStack(spacing: 8) {
                        Button {
                            SkyLiveController.copyToClipboard(err)
                            copiedErrorKind = "err"
                        } label: {
                            Label(
                                copiedErrorKind == "err" ? "已复制错误" : "复制错误",
                                systemImage: copiedErrorKind == "err" ? "checkmark" : "doc.on.doc"
                            )
                            .font(.system(size: 11, weight: .medium))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                        .tint(theme.danger)

                        Button {
                            SkyLiveController.copyToClipboard(sky.diagnosticLogReport())
                            copiedErrorKind = "log"
                        } label: {
                            Label(
                                copiedErrorKind == "log" ? "已复制诊断日志" : "复制诊断日志",
                                systemImage: copiedErrorKind == "log" ? "checkmark" : "doc.text"
                            )
                            .font(.system(size: 11, weight: .medium))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)

                        Spacer()
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(theme.danger.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(theme.danger.opacity(0.24), lineWidth: 1)
                )
            }
        }
        .padding(.horizontal, 16)
        .padding(.bottom, (sky.pendingGuardian != nil || !(sky.lastError ?? "").isEmpty) ? 6 : 0)
    }

    @ViewBuilder
    private var pinnedPermissionBanner: some View {
        if !sky.hasScreenPermission || !sky.hasAccessibilityPermission {
            HStack(spacing: 8) {
                Image(systemName: "lock.shield.fill")
                    .font(.system(size: 13))
                    .foregroundStyle(.orange)
                Text("需要系统权限才能看屏与操控键鼠")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                Spacer(minLength: 4)
                if !sky.hasScreenPermission {
                    Button("授权录屏") { sky.requestScreenPermission() }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .controlSize(.small)
                }
                if !sky.hasAccessibilityPermission {
                    Button("授权键鼠") { sky.requestAccessibilityPermission() }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .controlSize(.small)
                }
                Button("重启生效") { sky.relaunchApp(endpoint: sky.currentEndpoint) }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(Color.orange.opacity(0.11))
            .overlay(alignment: .bottom) {
                Divider().overlay(Color.orange.opacity(0.28))
            }
        }
    }

    // MARK: - Unified 44px Top Bar

    private var unifiedTopBar: some View {
        HStack(spacing: 10) {
            HStack(spacing: 7) {
                Circle()
                    .fill(orbColor)
                    .frame(width: 7.5, height: 7.5)
                    .animation(.easeInOut(duration: 0.2), value: sky.isActive)
                    .animation(.easeInOut(duration: 0.2), value: sky.isExecutingActions)
                    .animation(.easeInOut(duration: 0.2), value: sky.isThinking)
                    .accessibilityHidden(true)

                Text("Sky")
                    .font(.system(size: 14.5, weight: .semibold))
                    .foregroundStyle(theme.text)

                Text(sky.shortStatusLabel)
                    .font(.system(size: 12, weight: .regular))
                    .foregroundStyle(theme.secondary)
                    .lineLimit(1)
                    .accessibilityIdentifier("status")

                if let notice = sky.transientNotice, !notice.isEmpty {
                    Text("· \(notice)")
                        .font(.system(size: 11.5))
                        .foregroundStyle(theme.tertiary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                        .transition(.opacity)
                }
            }
            .animation(.easeOut(duration: 0.2), value: sky.transientNotice)

            Spacer(minLength: 8)

            // 1. Compact Thinking Effort pill
            Menu {
                Button {
                    sky.setReasoningEffort("none")
                } label: {
                    HStack {
                        Text("极速直出")
                        if sky.reasoningEffort == "none" { Image(systemName: "checkmark") }
                    }
                }
                Button {
                    sky.setReasoningEffort("low")
                } label: {
                    HStack {
                        Text("轻量思考")
                        if sky.reasoningEffort == "low" { Image(systemName: "checkmark") }
                    }
                }
                Button {
                    sky.setReasoningEffort("medium")
                } label: {
                    HStack {
                        Text("深度思考")
                        if sky.reasoningEffort == "medium" { Image(systemName: "checkmark") }
                    }
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: sky.reasoningEffort == "none" ? "bolt.fill" : "sparkles")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(sky.reasoningEffort == "none" ? theme.secondary : theme.accent)
                    Text(sky.reasoningEffortShortLabel)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(theme.text)
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(theme.surface)
                .clipShape(Capsule())
                .overlay(Capsule().stroke(theme.line, lineWidth: 1))
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .help("切换思考深度（直出 / 轻思 / 深思）")

            // 2. One-click Mic Mute / Unmute button (keeps WebSocket + screen watcher live)
            Button {
                sky.setMicEnabled(!sky.isMicEnabled)
            } label: {
                Image(systemName: sky.isMicEnabled ? "mic.fill" : "mic.slash.fill")
                    .font(.system(size: 12))
                    .foregroundStyle(
                        !sky.isActive ? theme.tertiary :
                        (sky.isMicEnabled ? theme.accent : .orange)
                    )
                    .frame(width: 26, height: 26)
                    .background(
                        sky.isActive && !sky.isMicEnabled
                            ? Color.orange.opacity(0.14)
                            : theme.surface
                    )
                    .clipShape(Circle())
                    .overlay(
                        Circle().stroke(
                            sky.isActive && !sky.isMicEnabled
                                ? Color.orange.opacity(0.45)
                                : theme.line,
                            lineWidth: 1
                        )
                    )
            }
            .buttonStyle(.plain)
            .disabled(!sky.isActive)
            .keyboardShortcut("m", modifiers: [.command, .shift])
            .help(sky.isMicEnabled ? "静音麦克风（⌘⇧M，保留屏幕连接）" : "取消静音（⌘⇧M）")

            // 3. Compact Voiceprint icon/pill
            voiceprintControl

            // 3. Crisp Stop / Connect button
            if !sky.isActive {
                Button {
                    if let onToggleConnection {
                        onToggleConnection()
                    } else {
                        sky.start(endpoint: sky.currentEndpoint, model: sky.resolvedModelName, enableMic: true)
                    }
                } label: {
                    Text("连接")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4.5)
                        .background(theme.accent)
                        .clipShape(Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("sky-live")
            } else if sky.isBusy {
                Button {
                    sky.triggerHumanInterrupt(reason: "stop_button")
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "stop.fill")
                            .font(.system(size: 8.5, weight: .bold))
                        Text("停止任务")
                            .font(.system(size: 11.5, weight: .semibold))
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4.5)
                    .background(theme.danger)
                    .clipShape(Capsule())
                }
                .buttonStyle(.plain)
                .help("立即停止当前任务（也可双击 Esc）")
                .accessibilityIdentifier("sky-live")
            } else {
                Button {
                    sky.stop()
                } label: {
                    Text("停止")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(theme.secondary)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(theme.surface)
                        .clipShape(Capsule())
                        .overlay(Capsule().stroke(theme.line, lineWidth: 1))
                }
                .buttonStyle(.plain)
                .help("断开连接并停止监听（也可双击 Esc）")
                .accessibilityIdentifier("sky-live")
            }

            // 4. Single Settings Sheet (avoids macOS 26 NSPopover animated-resize crash)
            Button {
                sky.refreshPermissions()
                sky.refreshAudioInputDevices()
                showSettingsPopover = true
            } label: {
                Image(systemName: "gearshape")
                    .font(.system(size: 13.5, weight: .regular))
                    .foregroundStyle(theme.secondary)
                    .frame(width: 26, height: 26)
                    .background(showSettingsPopover ? theme.hover : Color.clear)
                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            }
            .buttonStyle(.plain)
            .help("设置与系统权限")
            .sheet(isPresented: $showSettingsPopover) {
                SkySettingsPopoverView(
                    sky: sky,
                    theme: theme,
                    endpoint: endpoint,
                    modelName: modelName,
                    appearance: appearance,
                    onReconnect: {
                        showSettingsPopover = false
                        onReconnect?()
                    },
                    onToggleConnection: {
                        showSettingsPopover = false
                        if let onToggleConnection {
                            onToggleConnection()
                        } else if sky.isActive {
                            sky.stop()
                        } else {
                            sky.start(endpoint: sky.currentEndpoint, model: sky.resolvedModelName, enableMic: true)
                        }
                    },
                    onDismiss: {
                        showSettingsPopover = false
                    }
                )
            }
        }
        .padding(.horizontal, 16)
        .frame(height: 44)
        .background(theme.background)
    }

    @ViewBuilder
    private var voiceprintControl: some View {
        if sky.isEnrollingVoiceprint {
            Button {
                sky.cancelVoiceprintEnrollment()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "waveform")
                        .font(.system(size: 10.5))
                    Text("\(Int(sky.voiceprintProgress * 100))%")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(Color.purple)
                .clipShape(Capsule())
            }
            .buttonStyle(.plain)
            .help("点击取消声纹录制")
        } else if sky.voiceprintEnrolled {
            Menu {
                Button("重新录制声纹 (5s)") {
                    sky.beginVoiceprintEnrollment()
                }
                Button("清除声纹锁", role: .destructive) {
                    sky.clearVoiceprint()
                }
            } label: {
                ZStack(alignment: .bottomTrailing) {
                    Image(systemName: "person.wave.2.fill")
                        .font(.system(size: 12.5))
                        .foregroundStyle(theme.accent)
                        .frame(width: 26, height: 26)
                        .background(theme.surface)
                        .clipShape(Circle())
                        .overlay(Circle().stroke(theme.accent.opacity(0.35), lineWidth: 1))
                    Image(systemName: "lock.fill")
                        .font(.system(size: 7.5, weight: .bold))
                        .foregroundStyle(.white)
                        .padding(2.5)
                        .background(Circle().fill(theme.accent))
                        .offset(x: 2, y: 2)
                }
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .help("声纹已锁定 (\(sky.voiceprintBackend)) · 已过滤旁人 \(sky.bystanderBlockedCount) 次")
        } else {
            Button {
                sky.beginVoiceprintEnrollment()
            } label: {
                Image(systemName: "person.wave.2")
                    .font(.system(size: 12.5))
                    .foregroundStyle(theme.secondary)
                    .frame(width: 26, height: 26)
                    .background(theme.surface)
                    .clipShape(Circle())
                    .overlay(Circle().stroke(theme.line, lineWidth: 1))
            }
            .buttonStyle(.plain)
            .disabled(!sky.isActive)
            .help("录制 5 秒个人声纹锁（过滤旁人声音）")
        }
    }

    // MARK: - Centered Conversation Stream

    private var conversationStream: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 14) {
                    inlineBanners

                    if visibleLogs.isEmpty {
                        emptyStateView
                    } else {
                        LazyVStack(alignment: .leading, spacing: 14) {
                            ForEach(visibleLogs) { entry in
                                messageRow(entry)
                                    .id(entry.id)
                            }
                        }
                    }

                    Color.clear
                        .frame(height: 1)
                        .id("sky-chat-bottom")
                }
                .frame(maxWidth: 680)
                .padding(.horizontal, 20)
                .padding(.vertical, 16)
                .frame(maxWidth: .infinity)
            }
            .onChange(of: sky.logs.count) { _, _ in
                withAnimation(.easeOut(duration: 0.14)) {
                    proxy.scrollTo("sky-chat-bottom", anchor: .bottom)
                }
            }
            .onChange(of: sky.logs.last?.text ?? "") { _, _ in
                proxy.scrollTo("sky-chat-bottom", anchor: .bottom)
            }
            .onChange(of: sky.logs.last?.thinking ?? "") { _, _ in
                proxy.scrollTo("sky-chat-bottom", anchor: .bottom)
            }
        }
    }

    @ViewBuilder
    private var inlineBanners: some View {
        if sky.isEnrollingVoiceprint {
            VStack(alignment: .leading, spacing: 9) {
                HStack {
                    Image(systemName: "waveform.badge.mic")
                        .foregroundStyle(.purple)
                    Text("请自然朗读下面这句话（5 秒）")
                        .font(.system(size: 12.5, weight: .semibold))
                    Spacer()
                    Button("取消") { sky.cancelVoiceprintEnrollment() }
                        .buttonStyle(.plain)
                        .font(.system(size: 12))
                        .foregroundStyle(theme.secondary)
                }
                Text(SkyLiveController.voiceprintSamplePrompt)
                    .font(.system(size: 14.5, weight: .medium))
                    .foregroundStyle(theme.text)
                    .padding(.vertical, 8)
                    .padding(.horizontal, 11)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(theme.background)
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                HStack(spacing: 10) {
                    ProgressView(value: sky.voiceprintProgress)
                        .tint(.purple)
                    MiniVoiceBarsView(
                        level: sky.micLevel,
                        isActive: sky.micLevel > 0.045,
                        activeColor: .purple,
                        idleColor: theme.tertiary
                    )
                }
            }
            .padding(12)
            .background(Color.purple.opacity(0.07))
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(Color.purple.opacity(0.28), lineWidth: 1)
            )
        }
    }

    private var emptyStateView: some View {
        VStack(spacing: 10) {
            Image(systemName: "sparkles")
                .font(.system(size: 26, weight: .light))
                .foregroundStyle(theme.accent.opacity(0.85))
                .padding(.bottom, 2)
            Text("有什么我可以帮你？")
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(theme.text)
            Text("直接说话或输入指令，Sky 会看着屏幕实时帮你完成。")
                .font(.system(size: 12.5))
                .foregroundStyle(theme.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 96)
        .padding(.bottom, 48)
    }

    @ViewBuilder
    private func messageRow(_ entry: SkyLogEntry) -> some View {
        switch entry.role {
        case .user:
            HStack {
                Spacer(minLength: 72)
                Text(entry.text)
                    .font(.system(size: 13.5))
                    .lineSpacing(3)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(theme.ink)
                    .foregroundStyle(theme.onInk)
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
            }

        case .assistant:
            let hasThinking = !entry.thinking.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            let hasAnswer = !entry.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            VStack(alignment: .leading, spacing: 8) {
                if hasThinking {
                    SkyThinkingCardView(
                        thinking: entry.thinking,
                        isActive: entry.isThinkingActive,
                        theme: theme
                    )
                }
                if hasAnswer {
                    MarkdownTextView(text: entry.text, theme: theme)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

        case .action:
            SkyActionChipView(text: entry.text, theme: theme)

        case .guardian:
            HStack(alignment: .top, spacing: 7) {
                Image(systemName: "shield.lefthalf.filled")
                    .font(.system(size: 11.5))
                    .foregroundStyle(.orange)
                    .padding(.top, 2)
                Text(entry.text)
                    .font(.system(size: 12))
                    .foregroundStyle(theme.secondary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 11)
            .padding(.vertical, 7)
            .background(Color.orange.opacity(0.07))
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(Color.orange.opacity(0.22), lineWidth: 1)
            )

        case .system:
            EmptyView()
        }
    }

    private func floatingScreenPreview(_ image: NSImage) -> some View {
        ZStack(alignment: .topTrailing) {
            Image(nsImage: image)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .frame(width: 168, height: 105)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(theme.line, lineWidth: 1)
                )
                .shadow(color: .black.opacity(0.16), radius: 10, x: 0, y: 4)

            Button {
                sky.showScreenPreview = false
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .font(.system(size: 15))
                    .foregroundStyle(.white, Color.black.opacity(0.6))
            }
            .buttonStyle(.plain)
            .padding(5)
        }
        .padding(.top, 12)
        .padding(.trailing, 14)
        .transition(.opacity.combined(with: .scale(scale: 0.94, anchor: .topTrailing)))
    }

    // MARK: - Composer & Voice Indicator

    private var composerArea: some View {
        VStack(spacing: 8) {
            if showVoiceCaptionPill {
                HStack(spacing: 7) {
                    MiniVoiceBarsView(
                        level: sky.micLevel,
                        isActive: sky.isUserSpeaking || sky.isHearingSound,
                        activeColor: theme.accent,
                        idleColor: theme.tertiary
                    )
                    Text(
                        !sky.livePartialCaption.isEmpty
                            ? sky.livePartialCaption
                            : (sky.isUserSpeaking ? "正在听…" : "听到声音…")
                    )
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.secondary)
                    .lineLimit(1)
                    .truncationMode(.head)
                }
                .padding(.horizontal, 11)
                .frame(height: 26)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(Capsule().stroke(theme.line, lineWidth: 1))
                .transition(.opacity.combined(with: .move(edge: .bottom)))
            }

            HStack(alignment: .center, spacing: 10) {
                // Single sleek clickable 4-bar voice indicator (toggles mic mute)
                let voiceLit = sky.isMicEnabled && (sky.isUserSpeaking || sky.isHearingSound)
                Button {
                    sky.setMicEnabled(!sky.isMicEnabled)
                } label: {
                    ZStack {
                        MiniVoiceBarsView(
                            level: sky.isMicEnabled ? sky.micLevel : 0.0,
                            isActive: voiceLit,
                            activeColor: theme.accent,
                            idleColor: sky.isMicEnabled
                                ? theme.tertiary.opacity(0.55)
                                : theme.tertiary.opacity(0.25)
                        )
                        if !sky.isMicEnabled {
                            Capsule()
                                .fill(theme.tertiary.opacity(0.65))
                                .frame(width: 16, height: 1.4)
                                .rotationEffect(.degrees(-32))
                        }
                    }
                    .frame(width: 28, height: 26)
                    .background(
                        Capsule()
                            .fill(voiceLit ? theme.accent.opacity(0.12) : Color.clear)
                    )
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .disabled(!sky.isActive)
                .animation(.easeOut(duration: 0.18), value: voiceLit)
                .help(
                    sky.isMicEnabled
                        ? "麦克风已开启（\(sky.selectedMicName)），点击静音"
                        : "麦克风已静音，点击开启"
                )

                // Borderless multiline input
                TextField("说句话或输入指令…", text: $sky.draftPrompt, axis: .vertical)
                    .lineLimit(1...4)
                    .textFieldStyle(.plain)
                    .font(.system(size: 13.5))
                    .focused($composerFocused)
                    .onSubmit { sky.sendTypedPrompt() }
                    .disabled(!sky.isActive)

                // Trailing Send / Stop circular button
                let canSend = sky.isActive && !sky.draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                if !canSend && sky.isBusy {
                    Button {
                        sky.triggerHumanInterrupt(reason: "stop_button")
                    } label: {
                        Image(systemName: "stop.circle.fill")
                            .font(.system(size: 24))
                            .foregroundStyle(theme.danger)
                    }
                    .buttonStyle(.plain)
                    .help("停止当前任务")
                } else {
                    Button {
                        sky.sendTypedPrompt()
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.system(size: 24))
                            .foregroundStyle(canSend ? theme.ink : theme.tertiary.opacity(0.4))
                    }
                    .buttonStyle(.plain)
                    .disabled(!canSend)
                    .help(sky.isBusy ? "融入当前任务下一步" : "发送指令")
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(
                        (sky.isUserSpeaking || sky.isHearingSound)
                            ? theme.accent.opacity(0.45)
                            : theme.line,
                        lineWidth: 1
                    )
            )
            .shadow(color: .black.opacity(colorScheme == .dark ? 0.22 : 0.05), radius: 8, x: 0, y: 2)
        }
        .animation(.easeOut(duration: 0.18), value: showVoiceCaptionPill)
        .frame(maxWidth: 680)
        .padding(.horizontal, 20)
        .padding(.top, 6)
        .padding(.bottom, 14)
        .frame(maxWidth: .infinity)
        .background(theme.background)
    }
}

/// Compact 1-line thinking pill (collapsed by default even while streaming —
/// never pops a tall thinking card; click to inspect full text on demand).
struct SkyThinkingCardView: View {
    let thinking: String
    let isActive: Bool
    let theme: Theme

    @State private var isExpanded: Bool = false

    private var charCount: Int {
        thinking.trimmingCharacters(in: .whitespacesAndNewlines).count
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.easeInOut(duration: 0.16)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(theme.tertiary)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                    Image(systemName: "sparkles")
                        .font(.system(size: 10))
                        .foregroundStyle(theme.accent.opacity(isActive ? 1.0 : 0.78))
                        .symbolEffect(.pulse, isActive: isActive)
                    Text(isActive ? "思考中 · \(charCount) 字" : "思考 · \(charCount) 字")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.secondary)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 3.5)
                .background(theme.surface.opacity(isExpanded ? 0.9 : 0.55))
                .clipShape(Capsule())
                .overlay(Capsule().stroke(theme.line, lineWidth: 1))
            }
            .buttonStyle(.plain)

            if isExpanded {
                HStack(alignment: .top, spacing: 8) {
                    RoundedRectangle(cornerRadius: 1.5)
                        .fill(theme.accent.opacity(0.45))
                        .frame(width: 2)

                    ScrollView(.vertical, showsIndicators: true) {
                        Text(thinking)
                            .font(.system(size: 11.5))
                            .foregroundStyle(theme.secondary)
                            .lineSpacing(3)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 160)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(theme.surface.opacity(0.75))
                .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .stroke(theme.line, lineWidth: 1)
                )
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .onChange(of: isActive) { wasActive, nowActive in
            if wasActive && !nowActive && isExpanded {
                withAnimation(.easeInOut(duration: 0.16)) {
                    isExpanded = false
                }
            }
        }
    }
}

/// Muted 1-line inline tool-action chip (no loud purple box).
private struct SkyActionChipView: View {
    let text: String
    let theme: Theme
    @State private var expanded = false

    private var iconName: String {
        if text.contains("web_search") || text.contains("open_url") || text.contains("fetch_url") {
            return "globe"
        }
        if text.contains("绘制") || text.contains("drag") || text.contains("annotate") {
            return "pencil.tip"
        }
        if text.contains("shell") {
            return "terminal"
        }
        if text.contains("type") || text.contains("press") || text.contains("hotkey") {
            return "keyboard"
        }
        return "cursorarrow.click"
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Button {
                withAnimation(.easeInOut(duration: 0.14)) {
                    expanded.toggle()
                }
            } label: {
                Image(systemName: iconName)
                    .font(.system(size: 10.5))
                    .foregroundStyle(theme.tertiary)
            }
            .buttonStyle(.plain)

            Text(text)
                .font(.system(size: 11.5, design: .monospaced))
                .foregroundStyle(theme.secondary)
                .lineLimit(expanded ? nil : 1)
                .truncationMode(.tail)
                .multilineTextAlignment(.leading)
                .textSelection(.enabled)
                .onTapGesture {
                    withAnimation(.easeInOut(duration: 0.14)) {
                        expanded.toggle()
                    }
                }

            if expanded {
                Button {
                    SkyLiveController.copyToClipboard(text)
                } label: {
                    Image(systemName: "doc.on.doc")
                        .font(.system(size: 10))
                        .foregroundStyle(theme.tertiary)
                }
                .buttonStyle(.plain)
                .help("复制日志")
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(theme.surface.opacity(0.75))
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .stroke(theme.line, lineWidth: 1)
        )
        .contextMenu {
            Button("复制") {
                SkyLiveController.copyToClipboard(text)
            }
        }
    }
}

/// Grouped Apple-native settings popover for secondary/diagnostic controls.
private struct SkySettingsPopoverView: View {
    @ObservedObject var sky: SkyLiveController
    let theme: Theme
    let endpoint: Binding<String>?
    let modelName: Binding<String>?
    let appearance: Binding<String>?
    let onReconnect: () -> Void
    let onToggleConnection: () -> Void
    let onDismiss: () -> Void

    @State private var showDeveloperOptions: Bool = false
    @State private var copiedDiagnosticLogs: Bool = false

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("设置")
                    .font(.system(size: 13.5, weight: .semibold))
                Spacer()
                Button("完成") {
                    onDismiss()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 11)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    // Section 1: Zero-Config Live Status & One-Click Reconnect
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(sky.isActive ? "已连接 · \(sky.resolvedModelName.isEmpty ? "自动识别" : sky.resolvedModelName)" : "未连接实时服务")
                                .font(.system(size: 12, weight: .semibold))
                            Text("单次融合 · 全双工异步 · 动作抢占已默认开启")
                                .font(.system(size: 10))
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button(sky.isActive ? "重连" : "连接") {
                            onReconnect()
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(theme.accent)
                        .controlSize(.small)
                    }

                    Divider()

                    // Section 2: System Permissions (always clickable!)
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("系统权限")
                                .font(.system(size: 11.5, weight: .medium))
                                .foregroundStyle(.secondary)
                            Spacer()
                            if !sky.hasScreenPermission || !sky.hasAccessibilityPermission {
                                Button("重启生效") {
                                    sky.relaunchApp(endpoint: sky.currentEndpoint)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.mini)
                            }
                        }

                        HStack(spacing: 8) {
                            if sky.hasScreenPermission {
                                Button {
                                    sky.requestScreenPermission()
                                } label: {
                                    Label("录屏已就绪", systemImage: "checkmark.circle.fill")
                                        .font(.system(size: 11))
                                        .foregroundStyle(.green)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            } else {
                                Button {
                                    sky.requestScreenPermission()
                                } label: {
                                    Label("授权录屏", systemImage: "exclamationmark.triangle.fill")
                                        .font(.system(size: 11, weight: .medium))
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(.orange)
                                .controlSize(.small)
                            }

                            if sky.hasAccessibilityPermission {
                                Button {
                                    sky.requestAccessibilityPermission()
                                } label: {
                                    Label("键鼠已就绪", systemImage: "checkmark.circle.fill")
                                        .font(.system(size: 11))
                                        .foregroundStyle(.green)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            } else {
                                Button {
                                    sky.requestAccessibilityPermission()
                                } label: {
                                    Label("授权键鼠", systemImage: "exclamationmark.triangle.fill")
                                        .font(.system(size: 11, weight: .medium))
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(.orange)
                                .controlSize(.small)
                            }

                            Spacer()
                        }
                    }

                    Divider()

                    // Section 3: Microphone, Appearance & Reset
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("麦克风")
                                .font(.system(size: 11.5))
                                .foregroundStyle(.secondary)
                            Spacer()
                            Menu {
                                Button {
                                    sky.selectMicrophone(uid: "")
                                } label: {
                                    HStack {
                                        Text("跟随系统默认")
                                        if sky.selectedMicUID.isEmpty { Image(systemName: "checkmark") }
                                    }
                                }
                                Divider()
                                ForEach(sky.availableMics) { dev in
                                    Button {
                                        sky.selectMicrophone(uid: dev.uid)
                                    } label: {
                                        HStack {
                                            Text(dev.isVirtual ? "\(dev.name) (虚拟)" : dev.name)
                                            if dev.uid == sky.selectedMicUID { Image(systemName: "checkmark") }
                                        }
                                    }
                                }
                                Divider()
                                Button("刷新设备列表") { sky.refreshAudioInputDevices() }
                            } label: {
                                Text(sky.selectedMicName)
                                    .font(.system(size: 11.5))
                                    .lineLimit(1)
                                    .frame(maxWidth: 195, alignment: .trailing)
                            }
                            .menuStyle(.borderedButton)
                            .controlSize(.small)
                        }

                        if let appearance {
                            HStack {
                                Text("外观主题")
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(.secondary)
                                Spacer()
                                Picker("", selection: appearance) {
                                    Text("跟随系统").tag("system")
                                    Text("浅色").tag("light")
                                    Text("深色").tag("dark")
                                }
                                .labelsHidden()
                                .pickerStyle(.segmented)
                                .frame(width: 175)
                                .controlSize(.small)
                            }
                        }

                        HStack(spacing: 8) {
                            Button {
                                SkyLiveController.copyToClipboard(sky.diagnosticLogReport())
                                copiedDiagnosticLogs = true
                            } label: {
                                Label(
                                    copiedDiagnosticLogs ? "已复制诊断日志" : "复制诊断日志",
                                    systemImage: copiedDiagnosticLogs ? "checkmark" : "doc.on.doc"
                                )
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)

                            Spacer()
                            Button("清空对话", role: .destructive) {
                                sky.clearHistory()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }

                    Divider()

                    // Section 4: Non-animated Developer Options (zero popover resize)
                    VStack(alignment: .leading, spacing: 8) {
                        Button {
                            showDeveloperOptions.toggle()
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: showDeveloperOptions ? "chevron.down" : "chevron.right")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundStyle(.secondary)
                                Text("开发者高级选项")
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(.primary)
                                Spacer()
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)

                        if showDeveloperOptions {
                            VStack(alignment: .leading, spacing: 8) {
                                if let endpoint {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text("Base URL")
                                            .font(.system(size: 10.5))
                                            .foregroundStyle(.secondary)
                                        TextField("http://127.0.0.1:43500/v1", text: endpoint)
                                            .textFieldStyle(.roundedBorder)
                                            .controlSize(.small)
                                            .autocorrectionDisabled()
                                    }
                                    HStack(spacing: 6) {
                                        Button("DeepSeek :43500") {
                                            endpoint.wrappedValue = "http://127.0.0.1:43500/v1"
                                            onReconnect()
                                        }
                                        .buttonStyle(.bordered)
                                        .controlSize(.mini)
                                        Button("Inkling :43510") {
                                            endpoint.wrappedValue = "http://127.0.0.1:43510/v1"
                                            onReconnect()
                                        }
                                        .buttonStyle(.bordered)
                                        .controlSize(.mini)
                                        Spacer()
                                        Button(sky.isActive ? "断开" : "连接") {
                                            onToggleConnection()
                                        }
                                        .buttonStyle(.bordered)
                                        .controlSize(.mini)
                                    }
                                }
                                if let modelName {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text("Model")
                                            .font(.system(size: 10.5))
                                            .foregroundStyle(.secondary)
                                        TextField("deepseek-v41-native", text: modelName)
                                            .textFieldStyle(.roundedBorder)
                                            .controlSize(.small)
                                            .autocorrectionDisabled()
                                    }
                                }
                                HStack {
                                    Text("场景模式")
                                        .font(.system(size: 11))
                                        .foregroundStyle(.secondary)
                                    Spacer()
                                    Picker("", selection: Binding(
                                        get: { sky.skillProfile },
                                        set: { sky.setSkillProfile($0) }
                                    )) {
                                        Text("办公").tag("workspace")
                                        Text("通用").tag("general")
                                        Text("极速").tag("reflex")
                                    }
                                    .labelsHidden()
                                    .pickerStyle(.segmented)
                                    .frame(width: 155)
                                    .controlSize(.small)
                                }
                                Toggle("多卡共享 KV 交错加速", isOn: Binding(
                                    get: { sky.interleavedDualEngine },
                                    set: { sky.setFuseAndAsyncEnabled(interleaved: $0) }
                                ))
                                .font(.system(size: 11))
                                .toggleStyle(.switch)
                                .controlSize(.small)
                                Toggle("显示实时屏幕缩略预览", isOn: $sky.showScreenPreview)
                                    .font(.system(size: 11))
                                    .toggleStyle(.switch)
                                    .controlSize(.small)
                                Text(sky.memoryHUD.compactSummary)
                                    .font(.system(size: 9.5, design: .monospaced))
                                    .foregroundStyle(.secondary)
                                    .textSelection(.enabled)
                                    .lineLimit(2)
                            }
                            .padding(.top, 4)
                        }
                    }
                }
                .padding(16)
            }
        }
        .frame(width: 360, height: 390)
        .transaction { $0.animation = nil }
    }
}
