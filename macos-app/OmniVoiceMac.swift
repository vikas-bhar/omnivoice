import SwiftUI
import AppKit
import ApplicationServices
import AVFoundation
import Carbon

import Darwin

// MARK: - Local AI (llama-server) health check + auto-launch

enum LocalAIState: Equatable {
    case checking, starting, ready, failed
}

func descendantPIDs(of pid: pid_t) -> [pid_t] {
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
    task.arguments = ["-P", String(pid)]
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = pipe
    do {
        try task.run()
        task.waitUntilExit()
    } catch {
        return []
    }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    return String(data: data, encoding: .utf8)?
        .split(whereSeparator: { $0 == "\n" || $0 == "\r" || $0 == " " })
        .compactMap { pid_t($0) } ?? []
}

func allDescendantPIDs(of pid: pid_t, collected: inout Set<pid_t>) -> [pid_t] {
    var result: [pid_t] = []
    for child in descendantPIDs(of: pid) where collected.insert(child).inserted {
        result.append(child)
        result.append(contentsOf: allDescendantPIDs(of: child, collected: &collected))
    }
    return result
}

func terminateProcessTree(_ process: Process?) {
    guard let p = process else { return }
    let pid = p.processIdentifier
    var seen = Set<pid_t>()
    let children = allDescendantPIDs(of: pid, collected: &seen)
    p.terminate()
    for child in children { kill(child, SIGTERM) }
    let deadline = Date().addingTimeInterval(2.0)
    while Date() < deadline {
        if !p.isRunning && children.allSatisfy({ kill($0, 0) != 0 }) {
            break
        }
        Thread.sleep(forTimeInterval: 0.05)
    }
    for child in children where kill(child, 0) == 0 { kill(child, SIGKILL) }
    if p.isRunning { kill(p.processIdentifier, SIGKILL) }
}

func killTCPPort(_ port: Int) {
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
    task.arguments = ["-ti", "tcp:\(port)"]
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = pipe
    do {
        try task.run()
        task.waitUntilExit()
    } catch {
        return
    }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    let pids = String(data: data, encoding: .utf8)?
        .split(whereSeparator: { $0 == "\n" || $0 == "\r" || $0 == " " })
        .compactMap { pid_t($0) } ?? []
    for pid in pids { kill(pid, SIGTERM) }
    Thread.sleep(forTimeInterval: 0.5)
    for pid in pids where kill(pid, 0) == 0 { kill(pid, SIGKILL) }
}

final class LocalAI: ObservableObject {
    static let shared = LocalAI()

    @Published private(set) var state: LocalAIState = .checking
    @Published private(set) var detail: String = ""

    private let healthURL = URL(string: "http://127.0.0.1:8080/health")!
    private let binaryURL = URL(fileURLWithPath: "/Users/rakesh/.hermes/tools/llamacpp-metal-11671-darwin-arm64/llama-server")
    private let logURL = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
        .deletingLastPathComponent()
        .appendingPathComponent("omnivoice-llama-server.log")
    private let serverArgs = ["-hf", "Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M", "--port", "8080", "-np", "1", "-c", "1024"]

    private var process: Process?
    private var serverLog: FileHandle?
    private var pollTimer: Timer?
    private var launching = false

    private init() {}

    var statusText: String {
        switch state {
        case .checking: return "Local AI: Checking…"
        case .starting: return "Local AI: Starting…"
        case .ready:   return "Local AI: Ready"
        case .failed:  return "Local AI: Unavailable"
        }
    }

    var statusColor: Color {
        switch state {
        case .ready:     return .green
        case .starting:  return .orange
        case .failed:    return .red
        case .checking:  return .gray
        }
    }

    /// Call on launch and before each command. GETs /health; if unreachable and
    /// the server isn't already starting, launches llama-server in the background
    /// and polls until it reports ready. Never blocks the caller.
    func ensureRunning() {
        switch state {
        case .ready, .starting: return
        case .checking, .failed: break
        }
        pingHealth { healthy in
            if healthy {
                self.state = .ready
                self.detail = ""
            } else {
                self.launchIfNeeded()
            }
        }
    }

    /// Check health without launching anything.  Used at startup so opening
    /// OmniVoice never eagerly starts llama-server.
    func checkStatus() {
        pingHealth { healthy in
            if healthy {
                self.state = .ready
                self.detail = ""
            } else {
                self.state = .failed
                self.detail = "Local AI not running; it starts when an LLM command needs it."
            }
        }
    }

    private func pingHealth(completion: @escaping (Bool) -> Void) {
        var req = URLRequest(url: healthURL)
        req.timeoutInterval = 2
        URLSession.shared.dataTask(with: req) { _, resp, _ in
            let ok = (resp as? HTTPURLResponse)?.statusCode == 200
            DispatchQueue.main.async { completion(ok) }
        }.resume()
    }

    private func launchIfNeeded() {
        guard !launching else { return }
        guard FileManager.default.isExecutableFile(atPath: binaryURL.path) else {
            state = .failed
            detail = "llama-server binary not found"
            return
        }
        launching = true
        state = .starting
        detail = "launching llama-server (model downloads/loads on first run)…"

        let p = Process()
        p.executableURL = binaryURL
        p.arguments = serverArgs
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        p.environment = env

        // Stream server output to a log so the background process never blocks the UI.
        if let old = serverLog { try? old.close() }
        serverLog = nil
        if FileManager.default.fileExists(atPath: logURL.path) {
            serverLog = try? FileHandle(forWritingTo: logURL)
        } else {
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
            serverLog = try? FileHandle(forWritingTo: logURL)
        }
        if let log = serverLog {
            log.seekToEndOfFile()
            p.standardOutput = log
            p.standardError = log
        }

        do {
            try p.run()
            process = p
        } catch {
            launching = false
            state = .failed
            detail = "launch failed: \(error.localizedDescription)"
            return
        }
        startPolling()
    }

    private func startPolling() {
        pollTimer?.invalidate()
        let t = Timer(timeInterval: 2.0, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.pingHealth { healthy in
                if healthy {
                    self.pollTimer?.invalidate()
                    self.launching = false
                    self.state = .ready
                    self.detail = ""
                } else if let p = self.process, !p.isRunning {
                    self.pollTimer?.invalidate()
                    self.launching = false
                    self.state = .failed
                    self.detail = "llama-server exited (see ~/omnivoice-llama-server.log)"
                }
                // else: still starting (model downloading/loading) — stay .starting
            }
        }
        RunLoop.main.add(t, forMode: .common)
        pollTimer = t
    }

    /// Terminate the local llama-server on Quit so it cannot stay resident.
    func stop() {
        pollTimer?.invalidate()
        pollTimer = nil
        launching = false
        if let log = serverLog {
            try? log.close()
            serverLog = nil
        }
        if let p = process {
            if p.isRunning { terminateProcessTree(p) }
            process = nil
        }
        killTCPPort(8080)
        state = .failed
        detail = "Local AI stopped"
    }
}

// MARK: - Spoken replies (AVSpeechSynthesizer, non-blocking)

/// Speaks agent replies with the best installed Indian/English voice. The
/// synthesizer is asynchronous; each new utterance stops the previous one so
/// rapid replies barge in cleanly. The Mic handler calls stop() before capture.
final class AssistantVoice {
    static let shared = AssistantVoice()

    private let synthesizer = AVSpeechSynthesizer()
    private let voice: AVSpeechSynthesisVoice?
    private let rate: Float
    private let pitch: Float
    private var lastSpoken: String?
    private var lastSpokenAt = Date.distantPast

    private init() {
        rate = Self.clampedRate(
            ProcessInfo.processInfo.environment["OMNIVOICE_TTS_RATE"],
            default: 0.45,
            lower: 0.0,
            upper: 1.0,
        )
        pitch = Self.clampedRate(
            ProcessInfo.processInfo.environment["OMNIVOICE_TTS_PITCH"],
            default: 1.02,
            lower: 0.7,
            upper: 1.5,
        )
        voice = Self.preferredVoice()
    }

    private static func clampedRate(
        _ raw: String?,
        default fallback: Float,
        lower: Float,
        upper: Float,
    ) -> Float {
        guard let raw, let value = Float(raw) else { return fallback }
        return min(max(value, lower), upper)
    }

    private static func preferredVoice() -> AVSpeechSynthesisVoice? {
        let preferredLanguages = ["en-IN", "en-US"]
        let voices = AVSpeechSynthesisVoice.speechVoices()
        let candidates = preferredLanguages.flatMap { language in
            voices.filter { $0.language == language }
        }
        let premium = candidates.first { isPremium($0) }
        if let premium { return premium }
        if let enhanced = candidates.first(where: { isEnhanced($0) }) {
            return enhanced
        }
        let anyEnhanced = voices.first { isPremiumOrEnhanced($0) }
        return candidates.first ?? anyEnhanced ?? voices.first
    }

    private static func isPremium(_ voice: AVSpeechSynthesisVoice) -> Bool {
        String(describing: voice).lowercased().contains("quality: premium")
    }

    private static func isEnhanced(_ voice: AVSpeechSynthesisVoice) -> Bool {
        String(describing: voice).lowercased().contains("quality: enhanced")
    }

    private static func isPremiumOrEnhanced(_ voice: AVSpeechSynthesisVoice) -> Bool {
        isPremium(voice) || isEnhanced(voice)
    }

    func speak(_ text: String) {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        let now = Date()
        if clean == lastSpoken, now.timeIntervalSince(lastSpokenAt) < 1.0 {
            // Identical consecutive reply: do not stop/restart the synthesizer.
            return
        }
        synthesizer.stopSpeaking(at: .immediate)
        lastSpoken = clean
        lastSpokenAt = now
        let utterance = AVSpeechUtterance(string: clean)
        utterance.voice = voice
        utterance.rate = rate
        utterance.pitchMultiplier = pitch
        utterance.volume = 1.0
        synthesizer.speak(utterance)
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
    }
}

// MARK: - Floating click-through highlight box

/// Draws a transient highlight at a global screen rectangle. The window is
/// click-through so the user can keep interacting with the underlying app.
final class HighlightOverlay {
    static let shared = HighlightOverlay()

    private var window: NSWindow?

    func show(_ box: [Double]) {
        guard box.count == 4 else { return }
        let rect = CGRect(x: box[0], y: box[1], width: box[2], height: box[3])
        guard rect.width > 0, rect.height > 0 else { return }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.window?.orderOut(nil)
            let view = HighlightView(frame: rect)
            let window = NSWindow(
                contentRect: rect,
                styleMask: [.borderless],
                backing: .buffered,
                defer: false,
            )
            window.isOpaque = false
            window.backgroundColor = .clear
            window.hasShadow = false
            window.ignoresMouseEvents = true
            window.level = .floating
            window.collectionBehavior = [
                .canJoinAllSpaces,
                .stationary,
                .fullScreenAuxiliary,
            ]
            window.isReleasedWhenClosed = false
            window.contentView = view
            window.orderFrontRegardless()
            self.window = window

            NSAnimationContext.runAnimationGroup { context in
                context.duration = 3.0
                view.alphaValue = 0.0
            } completionHandler: {
                window.orderOut(nil)
                if self.window === window {
                    self.window = nil
                }
            }
        }
    }
}

final class HighlightView: NSView {
    override func draw(_ dirtyRect: NSRect) {
        let bounds = self.bounds
        NSColor.clear.setFill()
        NSBezierPath(rect: bounds).fill()

        NSColor.systemYellow.withAlphaComponent(0.12).setFill()
        NSBezierPath(rect: bounds).fill()

        let border = NSBezierPath(rect: bounds.insetBy(dx: 1, dy: 1))
        border.lineWidth = 2
        NSColor.systemYellow.withAlphaComponent(0.95).setStroke()
        border.stroke()
    }
}

// MARK: - Global actions / hotkeys / abort monitor

final class GlobalActions {
    static let shared = GlobalActions()

    weak var worker: StdioWorker?

    func startMic() {
        AssistantVoice.shared.stop()
        guard let worker else { return }
        worker.startMic()
    }
}

/// Carbon-backed global hotkeys: Option+Space and Control+Option+Space both
/// stop TTS and start microphone capture, even when OmniVoice is not frontmost.
final class GlobalHotKeys {
    static let shared = GlobalHotKeys()

    private var handler: EventHandlerRef?
    private var onTrigger: (() -> Void)?

    func register(_ callback: @escaping () -> Void) {
        onTrigger = callback
        guard handler == nil else { return }

        var eventType = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed),
        )
        let handlerUPP: EventHandlerUPP = { _, event, _ in
            guard let event else { return noErr }
            var hotKeyID = EventHotKeyID()
            let status = GetEventParameter(
                event,
                EventParamName(kEventParamDirectObject),
                EventParamType(typeEventHotKeyID),
                nil,
                MemoryLayout<EventHotKeyID>.size,
                nil,
                &hotKeyID,
            )
            guard status == noErr else { return noErr }
            if hotKeyID.id == 1 || hotKeyID.id == 2 {
                DispatchQueue.main.async {
                    GlobalHotKeys.shared.trigger()
                }
            }
            return noErr
        }
        let installStatus = InstallEventHandler(
            GetApplicationEventTarget(),
            handlerUPP,
            1,
            &eventType,
            nil,
            &handler,
        )
        guard installStatus == noErr else { return }

        let signature: OSType = 0x4F564341  // "OVCA"
        let spaceKey: UInt32 = 49  // kVK_ANSI_Space
        let combinations: [(UInt32, UInt32)] = [
            (spaceKey, UInt32(optionKey)),
            (spaceKey, UInt32(controlKey | optionKey)),
        ]
        for (index, modifiers) in combinations.enumerated() {
            let id = EventHotKeyID(signature: signature, id: UInt32(index + 1))
            RegisterEventHotKey(
                modifiers.0,
                modifiers.1,
                id,
                GetApplicationEventTarget(),
                0,
                nil,
            )
        }
    }

    func trigger() {
        onTrigger?()
    }
}

/// Global mouse/keyboard monitor. While a command is running, a mouse move
/// beyond 6px or any keypress asks the Python worker to abort the active
/// multi-step plan and clear its pending confirmation.
final class AutomationAbortMonitor {
    static let shared = AutomationAbortMonitor()

    private var mouseMonitor: Any?
    private var keyMonitor: Any?
    private var lastMouse: CGPoint?
    private var lastEsc: Date?
    private var active = false

    private let abortFlagURL = URL(fileURLWithPath: "/tmp/omnivoice-abort.flag")

    func start() {
        guard mouseMonitor == nil else { return }
        mouseMonitor = NSEvent.addGlobalMonitorForEvents(matching: .mouseMoved) { [weak self] event in
            guard let self else { return }
            self.mouseMoved(event.locationInWindow)
        }
        keyMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { [weak self] event in
            self?.keyPressed(event)
        }
    }

    func setActive(_ value: Bool) {
        active = value
        if value {
            lastEsc = nil
        } else {
            lastMouse = nil
        }
    }

    private func mouseMoved(_ point: CGPoint) {
        guard active else {
            lastMouse = point
            return
        }
        if let last = lastMouse {
            let dx = point.x - last.x
            let dy = point.y - last.y
            if (dx * dx + dy * dy).squareRoot() > 6 {
                abort()
                return
            }
        }
        lastMouse = point
    }

    private func keyPressed(_ event: NSEvent) {
        let isEscape = event.keyCode == 53  // kVK_Escape
        guard active else {
            if GlobalActions.shared.worker?.awaitingConfirmation == true {
                abort()
            }
            return
        }
        // A single Esc is deliberately not a stop: it is often an accidental
        // press while reading.  Two Esc presses within 1s abort immediately and
        // clear held modifiers/pending confirmation.  Any other key still aborts
        // the >6px/any-key safety behavior.
        if isEscape {
            let now = Date()
            if let last = lastEsc, now.timeIntervalSince(last) <= 1.0 {
                lastEsc = nil
                abortDouble()
            } else {
                lastEsc = now
            }
            return
        }
        abort()
    }

    /// Double-Esc: ask the worker to stop the plan, clear pending confirmation,
    /// release held modifiers, and deactivate the monitor so the next key is not
    /// treated as an escape.
    func abortDouble() {
        try? "abort".write(to: abortFlagURL, atomically: true, encoding: .utf8)
        GlobalActions.shared.worker?.send("__ABORT_AUTOMATION__")
        GlobalActions.shared.worker?.send("__CLEAR_HELD_KEYS__")
        GlobalActions.shared.worker?.send("__CLEAR_PENDING__")
        setActive(false)
        lastEsc = nil
    }

    func abort() {
        try? "abort".write(to: abortFlagURL, atomically: true, encoding: .utf8)
        GlobalActions.shared.worker?.send("__ABORT_AUTOMATION__")
    }

    /// Public entry point used by the global monitor/UI when automation must stop.
    func abortAutomation() {
        abort()
    }
}

// MARK: - Formatted command output

struct StepDisplay: Identifiable {
    let id = UUID()
    let index: Int
    let action: String
    let target: String
    let ok: Bool
    let message: String
}

struct TurnDisplay {
    let rawJSON: String
    let ok: Bool
    let executed: Bool
    let pending: Bool
    let blocked: Bool
    let cancelled: Bool
    let confidence: Double
    let summary: String
    let spoken: String
    let actionDomain: String
    let steps: [StepDisplay]
    let isClarification: Bool
    let question: String
    let highlightBox: [Double]?

    var statusSymbol: String {
        if isClarification { return "?" }
        if cancelled { return "⟲" }
        if pending { return "⏸" }
        if blocked { return "✕" }
        if ok { return "✓" }
        return "✕"
    }

    var statusText: String {
        if isClarification { return "Clarification" }
        if cancelled { return "Cancelled" }
        if pending { return "Needs confirmation" }
        if blocked { return "Blocked" }
        if ok && executed { return "Done" }
        if ok { return "OK" }
        return "Failed"
    }
}

/// Parse the JSON printed by `omnivoice_py.app --text` into a view model.
/// Returns nil when the output isn't JSON (e.g. mic-capture interim text).
func parseTurnOutput(_ raw: String) -> TurnDisplay? {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    guard let data = trimmed.data(using: .utf8),
          let json = try? JSONSerialization.jsonObject(with: data),
          let dict = json as? [String: Any] else { return nil }

    func bool(_ k: String) -> Bool { dict[k] as? Bool ?? false }
    func num(_ k: String) -> Double { (dict[k] as? NSNumber)?.doubleValue ?? 0 }
    func str(_ k: String) -> String { dict[k] as? String ?? "" }

    var steps: [StepDisplay] = []
    let payload = (dict["data"] as? [String: Any]) ?? (dict["result"] as? [String: Any])
    if let payload = payload,
       let rawSteps = payload["steps"] as? [[String: Any]] {
        for (i, s) in rawSteps.enumerated() {
            let action = (s["action_domain"] as? String) ?? (s["action"] as? String) ?? ""
            let target = (s["target"] as? String) ?? (s["value"] as? String) ?? ""
            let ok = (s["ok"] as? Bool) ?? true
            let message = (s["message"] as? String) ?? ""
            steps.append(StepDisplay(index: i + 1, action: action, target: target, ok: ok, message: message))
        }
    }

    let summary = str("summary")
    let message = str("message")
    let spoken = str("spoken")
    let displayText = str("display")
    let displaySummary = !displayText.isEmpty
        ? displayText
        : (!summary.isEmpty ? summary : (!message.isEmpty ? message : spoken))
    let isClarification = (str("action_domain") == "clarify")
        || bool("needs_clarification") || bool("clarification")
    let question = str("question")

    func highlightBox(from container: [String: Any]) -> [Double]? {
        let raw = container["highlight_box"] as? [Any]
        guard let raw, raw.count == 4 else { return nil }
        let values = raw.compactMap { ($0 as? NSNumber)?.doubleValue }
        guard values.count == 4 else { return nil }
        return values
    }

    let highlightBox = highlightBox(from: dict)
        ?? (payload.flatMap { highlightBox(from: $0) })

    return TurnDisplay(
        rawJSON: raw,
        ok: bool("ok"),
        executed: bool("executed"),
        pending: bool("pending"),
        blocked: bool("blocked"),
        cancelled: bool("cancelled"),
        confidence: num("confidence"),
        summary: displaySummary,
        spoken: spoken,
        actionDomain: str("action_domain"),
        steps: steps,
        isClarification: isClarification,
        question: question,
        highlightBox: highlightBox,
    )
}

// MARK: - Views

struct OutputView: View {
    let display: TurnDisplay

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text(display.statusSymbol).font(.headline)
                Text(display.statusText).font(.headline)
                if !display.actionDomain.isEmpty {
                    Text("· \(display.actionDomain)").foregroundStyle(.secondary)
                }
                if display.confidence > 0 {
                    Text("· conf \(String(format: "%.2f", display.confidence))").foregroundStyle(.secondary)
                }
                Spacer()
            }

            if display.isClarification {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        Text("?")
                            .font(.title2)
                            .bold()
                            .foregroundStyle(.white)
                        Text("Clarification needed")
                            .font(.headline)
                        Spacer()
                    }
                    Text(display.question.isEmpty ? display.summary : display.question)
                        .font(.body)
                        .textSelection(.enabled)
                    Text("Reply in the command box and press Run, or use Mic to clarify.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .background(Color.accentColor.opacity(0.12))
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.accentColor.opacity(0.45), lineWidth: 1)
                )
                .cornerRadius(8)
            } else if !display.summary.isEmpty {
                Text(display.summary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }

            if !display.steps.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(display.steps) { step in
                        HStack(alignment: .top, spacing: 6) {
                            Text("\(step.index).").foregroundStyle(.secondary).monospaced()
                            Text(step.ok ? "✓" : "✕").foregroundStyle(step.ok ? Color.green : Color.red)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(stepLine(step))
                                    .font(.system(.body, design: .monospaced))
                                    .textSelection(.enabled)
                                if !step.message.isEmpty {
                                    Text(step.message)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .textSelection(.enabled)
                                }
                            }
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, 4)
            }

            DisclosureGroup("Raw JSON (full details, copyable)") {
                Text(display.rawJSON)
                    .font(.system(.caption, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            .font(.subheadline)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func stepLine(_ s: StepDisplay) -> String {
        var line = s.action
        if !s.target.isEmpty { line += "  ·  \(s.target)" }
        return line
    }
}

struct StepEvent: Identifiable {
    let id = UUID()
    let step: Int
    var action: String
    var target: String
    var status: String
    var message: String
}

// MARK: - Persistent stdio-json worker

/// Keeps one `omnivoice_py.app --stdio-json` process alive for the app's
/// lifetime so `_pending`/confirmation state survives across turns. The worker
/// is restarted automatically only if it exits (up to a few times).
final class StdioWorker: ObservableObject {
    @Published private(set) var isRunning = false
    @Published private(set) var isListening = false
    @Published private(set) var lastTranscript = ""
    @Published private(set) var lastOutput = "Ready. Click Run or Mic."
    @Published private(set) var lastDisplay: TurnDisplay?
    @Published private(set) var awaitingConfirmation = false
    @Published private(set) var status = "Ready"
    @Published private(set) var stepLog: [StepEvent] = []

    private let pythonPath: String
    private let workDir: String
    private let llmURL: String

    private var process: Process?
    private var processGroupID: pid_t?
    private var stdinHandle: FileHandle?
    private var stdoutHandle: FileHandle?
    private var restartAttempts = 0
    private var exited = false
    private let readerQueue = DispatchQueue(label: "omnivoice.stdio.reader")
    private var buffer = Data()

    init(pythonPath: String, workDir: String, llmURL: String) {
        self.pythonPath = pythonPath
        self.workDir = workDir
        self.llmURL = llmURL
    }

    func start() {
        restartAttempts = 0
        startInternal()
    }

    private func startInternal() {
        guard process == nil || !process!.isRunning else { return }
        if let work = restartWork { work.cancel() }
        restartWork = nil
        exited = false

        let p = Process()
        p.executableURL = URL(fileURLWithPath: pythonPath)
        p.arguments = ["-m", "omnivoice_py.app", "--stdio-json", "--target", "macos"]
        p.currentDirectoryURL = URL(fileURLWithPath: workDir)
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = workDir
        env["OMNIVOICE_STDIO_EVENTS"] = "1"
        env["OMNIVOICE_LLM_URL"] = llmURL
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        p.environment = env

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        p.standardError = errPipe

        let outRead = outPipe.fileHandleForReading
        let inWrite = inPipe.fileHandleForWriting
        stdinHandle = inWrite
        stdoutHandle = outRead

        // Drain stderr so a chatty worker cannot block its pipe; it is not part
        // of the JSON-lines protocol on stdout.
        errPipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil }
        }

        outRead.readabilityHandler = { [weak self] handle in
            guard let self else { return }
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                self.readerQueue.async {
                    self.onWorkerExited()
                }
                return
            }
            self.readerQueue.async {
                self.append(data)
            }
        }

        do {
            try p.run()
        } catch {
            process = nil
            stdinHandle = nil
            stdoutHandle = nil
            outRead.readabilityHandler = nil
            DispatchQueue.main.async {
                self.status = "Worker launch failed: \(error.localizedDescription)"
                self.isRunning = false
            }
            return
        }

        process = p
        let pid = p.processIdentifier
        if pid > 0, setpgid(pid, pid) == 0 {
            processGroupID = pid
        }
        DispatchQueue.main.async {
            self.lastOutput = "Ready. Click Run or Mic."
            self.status = "Worker ready"
            self.isRunning = false
        }

        p.terminationHandler = { [weak self] _ in
            guard let self else { return }
            self.readerQueue.async {
                self.onWorkerExited()
            }
        }
    }

    private var restartWork: DispatchWorkItem?

    func send(_ command: String, clearPending: Bool = false) {
        let trimmed = command.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let isMic = trimmed == "__MIC__"
        let isControl = isMic
            || trimmed.hasPrefix("__REGION__")
            || trimmed == "__CLEAR_PENDING__"
            || trimmed == "__CLEAR_HELD_KEYS__"
            || trimmed == "__ABORT_AUTOMATION__"
        start()
        guard let stdin = stdinHandle, process?.isRunning == true else {
            AutomationAbortMonitor.shared.setActive(false)
            DispatchQueue.main.async {
                self.status = "Worker not running"
                self.isRunning = false
                self.isListening = false
            }
            return
        }
        DispatchQueue.main.async {
            self.isRunning = true
            self.awaitingConfirmation = false
            self.isListening = isMic
        }
        AutomationAbortMonitor.shared.setActive(!isControl)
        let payload = (clearPending ? "__CLEAR_PENDING__\n" : "") + trimmed + "\n"
        do {
            try stdin.write(contentsOf: Data(payload.utf8))
        } catch {
            AutomationAbortMonitor.shared.setActive(false)
            DispatchQueue.main.async {
                self.status = "Worker write failed: \(error.localizedDescription)"
                self.isRunning = false
            }
        }
    }

    /// Typed command: discard any old confirmation/pending turn before the
    /// new command is parsed, so a stale "requires_confirmation" cannot be
    /// applied to the new text.
    func sendNewCommand(_ command: String, mode: String? = nil) {
        if let mode {
            sendJSON(["mode": mode, "text": command], clearPending: true)
        } else {
            send(command, clearPending: true)
        }
    }

    /// Send a JSON-line command (used by the mode selector) while keeping the
    /// same worker lifecycle and abort-monitor behavior as plain commands.
    func sendJSON(_ payload: [String: Any], clearPending: Bool = false) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let line = String(data: data, encoding: .utf8)
        else {
            DispatchQueue.main.async {
                self.status = "Could not encode command"
            }
            return
        }
        start()
        guard let stdin = stdinHandle, process?.isRunning == true else {
            AutomationAbortMonitor.shared.setActive(false)
            DispatchQueue.main.async {
                self.status = "Worker not running"
                self.isRunning = false
                self.isListening = false
            }
            return
        }
        DispatchQueue.main.async {
            self.isRunning = true
            self.awaitingConfirmation = false
            self.isListening = false
        }
        AutomationAbortMonitor.shared.setActive(true)
        let prefix = clearPending ? "__CLEAR_PENDING__\n" : ""
        do {
            try stdin.write(contentsOf: Data((prefix + line + "\n").utf8))
        } catch {
            AutomationAbortMonitor.shared.setActive(false)
            DispatchQueue.main.async {
                self.status = "Worker write failed: \(error.localizedDescription)"
                self.isRunning = false
            }
        }
    }

    /// UI Stop: abort the active plan and clear pending confirmation/held keys.
    func stopAutomation() {
        send("__ABORT_AUTOMATION__")
    }

    /// Clear the UI's stale confirmation state immediately when the command
    /// field changes. If the worker is idle and waiting for a confirmation,
    /// also send the silent reset so the backend cannot apply the old
    /// `requires_confirmation`/`pending` to the new text. `sendNewCommand`
    /// sends the same reset before every real command as a safety net.
    func clearPendingUI() {
        DispatchQueue.main.async {
            let shouldReset = self.awaitingConfirmation && !self.isRunning
            self.awaitingConfirmation = false
            self.status = "Worker ready"
            guard shouldReset,
                let stdin = self.stdinHandle,
                self.process?.isRunning == true
            else { return }
            do {
                try stdin.write(contentsOf: Data("__CLEAR_PENDING__\n".utf8))
            } catch {
                self.status = "Worker write failed: \(error.localizedDescription)"
            }
        }
    }

    func showMessage(_ text: String) {
        AutomationAbortMonitor.shared.setActive(false)
        DispatchQueue.main.async {
            self.lastOutput = text
            self.lastDisplay = nil
            self.isRunning = false
            self.isListening = false
            self.awaitingConfirmation = false
            self.status = "Worker ready"
        }
    }

    func startMic() {
        // Barge-in: never let the microphone hear the assistant's reply.
        AssistantVoice.shared.stop()
        showMessage("Listening... Speak now")
        send("__MIC__")
    }

    private func append(_ data: Data) {
        buffer.append(data)
        while let newline = buffer.firstIndex(of: 10) {
            let lineData = buffer[buffer.startIndex..<newline]
            buffer.removeSubrange(buffer.startIndex...newline)
            guard let line = String(data: lineData, encoding: .utf8),
                  !line.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            else { continue }
            handleLine(line)
        }
    }

    private func handleLine(_ line: String) {
        guard let data = line.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data),
              let dict = json as? [String: Any]
        else {
            AutomationAbortMonitor.shared.setActive(false)
            DispatchQueue.main.async {
                self.lastOutput = line
                self.lastDisplay = nil
                self.isRunning = false
                self.isListening = false
                self.status = "Worker ready"
            }
            return
        }

        if let event = dict["event"] as? String, event.hasPrefix("step_") {
            DispatchQueue.main.async {
                self.applyStepEvent(dict)
                self.status = "Running"
            }
            return
        }

        let display = parseTurnOutput(line)
        let pending = dict["pending"] as? Bool ?? false
        let requires = dict["requires_confirmation"] as? Bool ?? false
        let cancelled = dict["cancelled"] as? Bool ?? false
        let useKokoro = dict["use_kokoro"] as? Bool ?? false
        let transcript = dict["transcript"] as? String ?? ""
        DispatchQueue.main.async {
            AutomationAbortMonitor.shared.setActive(false)
            guard let display else {
                self.lastOutput = line
                self.lastDisplay = nil
                self.isRunning = false
                self.isListening = false
                self.status = "Worker ready"
                return
            }
            if let box = display.highlightBox {
                HighlightOverlay.shared.show(box)
            }
            self.lastOutput = line
            self.lastDisplay = display
            let speechText = display.spoken.isEmpty ? display.summary : display.spoken
            if !speechText.isEmpty && !useKokoro {
                AssistantVoice.shared.speak(speechText)
            }
            if !transcript.isEmpty {
                self.lastTranscript = transcript
            }
            self.isRunning = false
            self.isListening = false
            self.awaitingConfirmation = (pending || requires) && !cancelled
            self.status = "Worker ready"
        }
    }

    private func applyStepEvent(_ dict: [String: Any]) {
        let event = dict["event"] as? String ?? ""
        let step = dict["step"] as? Int ?? 0
        let action = dict["action_domain"] as? String ?? ""
        let target = dict["target"] as? String ?? ""
        let message = (dict["message"] as? String) ?? (dict["reason"] as? String) ?? ""
        let status: String
        switch event {
        case "step_started":
            status = (dict["planned"] as? Bool == true) ? "planned" : "running"
        case "step_done":
            status = "done"
        case "step_failed":
            status = "failed"
        default:
            status = "blocked"
        }
        if let index = self.stepLog.firstIndex(where: { $0.step == step }) {
            self.stepLog[index].status = status
            self.stepLog[index].message = message
            if !action.isEmpty { self.stepLog[index].action = action }
            if !target.isEmpty { self.stepLog[index].target = target }
        } else {
            self.stepLog.append(
                StepEvent(
                    step: step,
                    action: action,
                    target: target,
                    status: status,
                    message: message,
                )
            )
            if self.stepLog.count > 100 {
                self.stepLog.removeFirst(self.stepLog.count - 100)
            }
        }
    }

    private func onWorkerExited() {
        guard !exited else { return }
        exited = true
        AutomationAbortMonitor.shared.setActive(false)
        let shouldRestart = !intentionallyStopped && restartAttempts < 5
        if shouldRestart { restartAttempts += 1 }
        DispatchQueue.main.async {
            self.isRunning = false
            self.isListening = false
            self.stdoutHandle?.readabilityHandler = nil
            self.stdoutHandle = nil
            self.stdinHandle = nil
            self.process = nil
            if self.intentionallyStopped {
                self.status = "Worker stopped"
                return
            }
            if shouldRestart {
                self.status = "Worker exited; restarting…"
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                    guard let self else { return }
                    self.startInternal()
                }
            } else {
                self.status = "Worker exited; click Run to retry"
            }
        }
    }

    /// Quit/hard-exit path: ask Python to clean up its llama-server, wait briefly,
    /// then terminate the worker and any descendants.  Safe to call more than once.
    private func terminateWorkerTree() {
        if let pgid = processGroupID {
            kill(-pgid, SIGTERM)
        }
        terminateProcessTree(process)
        if let pgid = processGroupID {
            kill(-pgid, SIGKILL)
        }
        // The Python worker owns :8081 and may have spawned :8080 itself;
        // catch escaped/reparented children before the app exits.
        killTCPPort(8080)
        killTCPPort(8081)
        processGroupID = nil
    }

    func shutdown() {
        intentionallyStopped = true
        if let work = restartWork { work.cancel() }
        restartWork = nil
        if let stdin = stdinHandle {
            try? stdin.write(contentsOf: Data("__SHUTDOWN__\n".utf8))
            try? stdin.close()
        }
        stdinHandle = nil

        let shutdownDeadline = Date().addingTimeInterval(1.0)
        while let p = process, p.isRunning, Date() < shutdownDeadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if let p = process, p.isRunning {
            p.terminate()
        }
        let waitDeadline = Date().addingTimeInterval(2.0)
        while let p = process, p.isRunning, Date() < waitDeadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        terminateWorkerTree()
        if let handle = stdoutHandle { handle.readabilityHandler = nil }
        stdoutHandle = nil
        process = nil
        DispatchQueue.main.async {
            self.isRunning = false
            self.status = "Worker stopped"
        }
    }

    /// Stop the worker (not used by the UI today, but useful for tests/teardown).
    func stop() {
        shutdown()
    }

    private var intentionallyStopped = false
}

// MARK: - Screen-region picker

/// Borderless drag-to-select overlay used to pick a screen rectangle.
/// The window covers all displays and reports the finished rectangle in
/// global screen coordinates; the owner closes it before capturing so the
/// selection chrome is not included in the crop.
struct RegionPickerView: View {
    let origin: CGPoint
    let size: CGSize
    let onFinish: (CGRect) -> Void

    @State private var start: CGPoint?
    @State private var current: CGPoint?

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.black.opacity(0.001)
                .frame(width: size.width, height: size.height)
                .contentShape(Rectangle())
                .gesture(dragGesture)

            if let start, let current {
                let rect = CGRect(
                    x: min(start.x, current.x),
                    y: min(start.y, current.y),
                    width: abs(current.x - start.x),
                    height: abs(current.y - start.y),
                ).standardized
                Path { path in
                    path.addRect(rect)
                }
                .stroke(Color.yellow, lineWidth: 2)
                .frame(width: size.width, height: size.height)
            }
        }
        .frame(width: size.width, height: size.height)
    }

    private var dragGesture: some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                if start == nil { start = value.startLocation }
                current = value.location
            }
            .onEnded { value in
                guard let start else { return }
                let end = value.location
                let rect = CGRect(
                    x: min(start.x, end.x),
                    y: min(start.y, end.y),
                    width: abs(end.x - start.x),
                    height: abs(end.y - start.y),
                ).standardized
                guard rect.width >= 4, rect.height >= 4 else { return }
                let screenRect = CGRect(
                    x: origin.x + rect.minX,
                    y: origin.y + rect.minY,
                    width: rect.width,
                    height: rect.height,
                )
                onFinish(screenRect)
            }
    }
}

final class RegionSelectionState: ObservableObject {
    var window: NSWindow?
}

final class RegionPickerWindow: NSWindow {
    private var onFinish: ((CGRect) -> Void)?

    init(origin: CGPoint, size: CGSize, onFinish: @escaping (CGRect) -> Void) {
        let frame = CGRect(origin: origin, size: size)
        super.init(
            contentRect: frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false,
        )
        self.onFinish = onFinish
        isOpaque = false
        backgroundColor = NSColor.clear
        hasShadow = false
        ignoresMouseEvents = false
        level = .floating
        collectionBehavior = [
            .canJoinAllSpaces,
            .stationary,
            .fullScreenAuxiliary,
        ]
        isReleasedWhenClosed = false

        let view = RegionPickerView(origin: origin, size: size, onFinish: onFinish)
        contentView = NSHostingView(rootView: view)
        title = ""
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not used")
    }

    func finish(_ rect: CGRect) {
        // Capture after the overlay is gone so the rectangle itself is not in
        // the screenshot.
        orderOut(nil)
        onFinish?(rect)
    }
}

// MARK: - Floating HUD primitives

/// Frosted material backed by NSVisualEffectView so the pill/card blend with
/// the desktop instead of looking like an opaque SwiftUI panel.
struct VisualEffectView: NSViewRepresentable {
    let material: NSVisualEffectView.Material
    let blendingMode: NSVisualEffectView.BlendingMode
    let state: NSVisualEffectView.State
    let isEmphasized: Bool

    init(
        material: NSVisualEffectView.Material = .hudWindow,
        blendingMode: NSVisualEffectView.BlendingMode = .behindWindow,
        state: NSVisualEffectView.State = .active,
        isEmphasized: Bool = true,
    ) {
        self.material = material
        self.blendingMode = blendingMode
        self.state = state
        self.isEmphasized = isEmphasized
    }

    func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        view.material = material
        view.blendingMode = blendingMode
        view.state = state
        view.isEmphasized = isEmphasized
        return view
    }

    func updateNSView(_ view: NSVisualEffectView, context: Context) {
        view.material = material
        view.blendingMode = blendingMode
        view.state = state
        view.isEmphasized = isEmphasized
    }
}

private struct GlassCard<Content: View>: View {
    let content: Content

    init(@ViewBuilder content: () -> Content) {
        self.content = content()
    }

    var body: some View {
        content
            .padding(16)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(
                VisualEffectView(
                    material: .hudWindow,
                    blendingMode: .behindWindow,
                    state: .active,
                    isEmphasized: true,
                )
                .ignoresSafeArea()
            )
            .background(Color.black.opacity(0.32))
            .clipShape(RoundedRectangle(cornerRadius: 28, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 28, style: .continuous)
                    .stroke(Color.white.opacity(0.12), lineWidth: 1)
            )
            .shadow(color: .black.opacity(0.45), radius: 24, y: 12)
    }
}

enum HUDWaveState: Equatable {
    case idle, listening, running
}

private struct WaveformBars: View {
    let state: HUDWaveState

    var body: some View {
        TimelineView(.animation) { context in
            let t = context.date.timeIntervalSinceReferenceDate
            HStack(spacing: 3) {
                ForEach(0..<5, id: \.self) { index in
                    let idle = state == .idle
                    let pulse = 0.5 + 0.5 * sin(t * 2.2 + Double(index) * 0.85)
                    let height: CGFloat = idle ? 4 : 7 + 11 * pulse * (state == .listening ? 1 : 0.65)
                    let width: CGFloat = idle ? 7 : 4
                    let opacity: CGFloat = idle ? 0.22 : (state == .running ? 0.72 + 0.18 * sin(t * 1.7) : 0.92)
                    Capsule()
                        .fill(Color.white.opacity(opacity))
                        .frame(width: width, height: height)
                }
            }
            .frame(width: 82, height: 22)
        }
    }
}

private struct StepLogView: View {
    let steps: [StepEvent]

    private func label(_ status: String) -> String {
        switch status {
        case "done": return "step_done"
        case "failed": return "step_failed"
        case "blocked": return "step_blocked"
        default: return "step_started"
        }
    }

    private func color(_ status: String) -> Color {
        switch status {
        case "done": return .green
        case "failed": return .red
        case "blocked": return .orange
        default: return .accentColor
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Steps").font(.caption).bold()
                Spacer()
                Text(steps.map { label($0.status) }.suffix(3).joined(separator: " · "))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            ForEach(steps.suffix(12)) { step in
                HStack(spacing: 6) {
                    Text("#\(step.step)").font(.caption2.monospaced()).foregroundStyle(.secondary)
                    Text(step.action).font(.caption).lineLimit(1)
                    if !step.target.isEmpty {
                        Text("· \(step.target)").font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    }
                    Spacer(minLength: 0)
                    Text(label(step.status))
                        .font(.caption2)
                        .foregroundStyle(color(step.status))
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct ContentView: View {
    @State private var commandText = ""
    @State private var executionMode = "background"
    @StateObject private var localAI = LocalAI.shared
    @StateObject private var worker = StdioWorker(
        pythonPath: "/Users/rakesh/.hermes/tools/python-3.14.9+20261021-darwin-arm64/bin/python3",
        workDir: "/Users/rakesh/OmniVoice",
        llmURL: "http://127.0.0.1:8080/v1/chat/completions"
    )

    let pyPath = "/Users/rakesh/.hermes/tools/python-3.14.9+20261021-darwin-arm64/bin/python3"
    let workDir = "/Users/rakesh/OmniVoice"

    @State private var axTrusted: Bool? = nil
    @State private var axTestOutput: String = "Not tested"
    @StateObject private var regionState = RegionSelectionState()
    @State private var isExpanded = false
    @State private var detailsOpen = false
    @State private var escapeMonitor: Any?

    private var isBusy: Bool {
        worker.isRunning || worker.isListening
    }

    private var plannerLabel: String {
        let url = ProcessInfo.processInfo.environment["OMNIVOICE_PLANNER_URL"] ?? ""
        let apiKey = ProcessInfo.processInfo.environment["OMNIVOICE_PLANNER_API_KEY"]
        let lower = url.lowercased()
        let isRemote = !url.isEmpty
            && !url.hasPrefix("http://127.0.0.1")
            && !url.hasPrefix("http://localhost")
        if lower.contains("google") || lower.contains("gemini") || isRemote {
            return "Gemini"
        }
        if apiKey != nil, url.isEmpty {
            return "Gemini"
        }
        return "Local"
    }

    private var waveState: HUDWaveState {
        if worker.isListening { return .listening }
        if worker.isRunning { return .running }
        return .idle
    }

    private var responseText: String {
        guard let display = worker.lastDisplay else { return worker.lastOutput }
        if display.isClarification {
            return display.question.isEmpty ? display.summary : display.question
        }
        return display.summary.isEmpty ? worker.lastOutput : display.summary
    }

    private func setExpanded(_ value: Bool, animate: Bool = true) {
        guard isExpanded != value else { return }
        isExpanded = value
        DispatchQueue.main.async { [self] in
            guard let window = NSApp.windows.first(where: { $0.isVisible }) else { return }
            self.configureHUDWindow(expanded: value, window: window, animate: animate)
        }
    }

    private func configureHUDWindow(expanded: Bool, window: NSWindow, animate: Bool) {
        let screen = window.screen ?? NSScreen.main ?? NSScreen.screens.first
        window.styleMask = [.borderless]
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = true
        window.level = .floating
        window.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary]
        window.isMovableByWindowBackground = true

        let pill = (window.frame.width <= 320 && window.frame.height <= 60)
            ? window.frame
            : pillFrame(screen: screen)
        let frame = expanded ? expandedFrame(screen: screen, pill: pill)
                            : pillFrame(screen: screen)
        if animate {
            NSAnimationContext.runAnimationGroup { context in
                context.duration = 0.22
                window.animator().setFrame(frame, display: true)
            }
        } else {
            window.setFrame(frame, display: true)
        }
    }

    private func pillFrame(screen: NSScreen?) -> NSRect {
        let visible = screen?.visibleFrame ?? screen?.frame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        return NSRect(
            x: visible.midX - 140,
            y: visible.maxY - 44 - 18,
            width: 280,
            height: 44,
        )
    }

    private func expandedFrame(screen: NSScreen?, pill: NSRect) -> NSRect {
        let visible = screen?.visibleFrame ?? screen?.frame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let width = 460.0
        let height = 620.0
        let x = pill.midX - width / 2
        let top = pill.minY - 16
        let y = max(visible.minY, top - height)
        return NSRect(x: x, y: y, width: width, height: height)
    }

    private func installEscapeMonitor() {
        guard escapeMonitor == nil else { return }
        escapeMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            guard event.keyCode == 53, // kVK_Escape
                  isExpanded,
                  !isBusy,
                  !worker.awaitingConfirmation
            else { return event }
            setExpanded(false)
            return nil
        }
    }

    private func removeEscapeMonitor() {
        if let escapeMonitor {
            NSEvent.removeMonitor(escapeMonitor)
        }
        escapeMonitor = nil
    }

    private var pillDragGesture: some Gesture {
        DragGesture(minimumDistance: 2)
            .onEnded { value in
                guard let window = NSApp.windows.first(where: { $0.isVisible }) else { return }
                let frame = window.frame
                window.setFrameOrigin(
                    NSPoint(
                        x: frame.origin.x + value.translation.width,
                        y: frame.origin.y + value.translation.height,
                    )
                )
            }
    }

    private var pillView: some View {
        ZStack {
            Capsule()
                .fill(Color.black.opacity(0.26))
            VisualEffectView(
                material: .hudWindow,
                blendingMode: .behindWindow,
                state: .active,
                isEmphasized: true,
            )
            .clipShape(Capsule())
            Capsule()
                .stroke(Color.white.opacity(0.13), lineWidth: 1)
        }
        .frame(width: 280, height: 44)
        .shadow(color: .black.opacity(0.35), radius: 16, y: 6)
        .overlay(alignment: .center) {
            HStack(spacing: 8) {
                WaveformBars(state: waveState)

                Button { runMicCapture() } label: {
                    ZStack {
                        Circle()
                            .fill(Color.white.opacity(worker.isListening ? 0.22 : 0.10))
                        Image(systemName: worker.isListening ? "waveform" : "mic")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(.white.opacity(worker.isListening ? 1 : 0.9))
                    }
                    .frame(width: 24, height: 24)
                }
                .buttonStyle(.plain)
                .disabled(worker.isListening || worker.isRunning)
                .help("Mic / barge-in")

                Button { beginRegionSelection() } label: {
                    Image(systemName: "rectangle.dashed")
                        .font(.system(size: 12))
                        .foregroundStyle(.white.opacity(0.9))
                        .frame(width: 22, height: 22)
                }
                .buttonStyle(.plain)
                .disabled(worker.isRunning)
                .help("Circle / select region")

                Spacer(minLength: 0)

                if worker.isRunning {
                    Button { worker.stopAutomation() } label: {
                        Circle()
                            .fill(Color.red)
                            .frame(width: 8, height: 8)
                    }
                    .buttonStyle(.plain)
                    .frame(width: 16, height: 16)
                    .help("Stop")
                }

                Button { setExpanded(!isExpanded) } label: {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.up")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.92))
                        .frame(width: 20, height: 20)
                }
                .buttonStyle(.plain)
                .help(isExpanded ? "Collapse" : "Expand")
            }
            .padding(.horizontal, 10)
        }
        .contentShape(Capsule())
        .gesture(pillDragGesture)
    }

    private var modeLabel: (String) -> String = { mode in
        switch mode {
        case "dry_run": return "Dry run"
        case "guide": return "Guide"
        case "background": return "Background"
        default: return "Drive"
        }
    }

    private var expandedView: some View {
        GlassCard {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 8) {
                    Image(systemName: "waveform")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.9))
                    Text("OmniVoice")
                        .font(.headline)
                    Spacer(minLength: 0)
                    HStack(spacing: 4) {
                        Circle()
                            .fill(plannerLabel == "Gemini" ? .purple : .green)
                            .frame(width: 6, height: 6)
                        Text(plannerLabel)
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.85))
                    }
                    if worker.isRunning {
                        Button("Stop") { worker.stopAutomation() }
                            .buttonStyle(.plain)
                            .font(.caption2)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.red.opacity(0.85), in: Capsule())
                    }
                    Button {
                        detailsOpen.toggle()
                    } label: {
                        Image(systemName: detailsOpen ? "chevron.down" : "chevron.right")
                            .font(.caption)
                            .foregroundStyle(.white.opacity(0.75))
                            .frame(width: 22, height: 22)
                    }
                    .buttonStyle(.plain)
                    .help("Details")
                    Button {
                        setExpanded(false)
                    } label: {
                        Image(systemName: "xmark")
                            .font(.caption)
                            .foregroundStyle(.white.opacity(0.75))
                            .frame(width: 22, height: 22)
                    }
                    .buttonStyle(.plain)
                    .help("Collapse")
                }

                HStack(spacing: 4) {
                    ForEach(["dry_run", "guide", "background", "drive"], id: \.self) { mode in
                        Button {
                            executionMode = mode
                        } label: {
                            Text(modeLabel(mode))
                                .font(.caption2)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(
                                    executionMode == mode
                                        ? Color.white.opacity(0.20)
                                        : Color.white.opacity(0.06),
                                    in: Capsule(),
                                )
                                .foregroundStyle(.white.opacity(executionMode == mode ? 1 : 0.72))
                        }
                        .buttonStyle(.plain)
                    }
                }

                HStack(spacing: 8) {
                    TextField("Type a command...", text: $commandText)
                        .textFieldStyle(.plain)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                        .onSubmit(runTextCommand)

                    Button(worker.isRunning ? "Working..." : "Run") {
                        runTextCommand()
                    }
                    .buttonStyle(.plain)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(
                        worker.isRunning ? Color.white.opacity(0.25) : Color.accentColor.opacity(0.9),
                        in: Capsule(),
                    )
                    .disabled(worker.isRunning || commandText.trimmingCharacters(in: .whitespaces).isEmpty)

                    Button(worker.isListening ? "Listening..." : "Mic") {
                        runMicCapture()
                    }
                    .buttonStyle(.plain)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .background(Color.white.opacity(0.08), in: Capsule())
                    .disabled(worker.isListening || worker.isRunning)

                    Button("Circle") {
                        beginRegionSelection()
                    }
                    .buttonStyle(.plain)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .background(Color.white.opacity(0.08), in: Capsule())
                    .keyboardShortcut("r", modifiers: [.command, .option])
                    .disabled(worker.isRunning)
                }

                if worker.awaitingConfirmation {
                    confirmationCard
                } else {
                    responseCard
                }

                StepLogView(steps: worker.stepLog)

                if detailsOpen {
                    detailsView
                }
            }
        }
        .frame(width: 460, height: 620)
    }

    private var confirmationCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Confirmation").font(.caption.bold())
            Text("This action needs approval before it runs.")
                .font(.caption)
                .foregroundStyle(.white.opacity(0.75))
            HStack(spacing: 8) {
                Button("Approve") { worker.send("yes") }
                    .buttonStyle(.plain)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(Color.green.opacity(0.9), in: Capsule())
                Button("Cancel") { worker.send("no") }
                    .buttonStyle(.plain)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(Color.white.opacity(0.10), in: Capsule())
                    .keyboardShortcut(.cancelAction)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color.yellow.opacity(0.10), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(Color.yellow.opacity(0.35), lineWidth: 1)
        )
    }

    private var responseCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text(worker.lastDisplay?.statusText ?? "Response")
                    .font(.caption.bold())
                if let confidence = worker.lastDisplay?.confidence, confidence > 0 {
                    Text("conf \(String(format: "%.2f", confidence))")
                        .font(.caption2)
                        .foregroundStyle(.white.opacity(0.55))
                }
                Spacer(minLength: 0)
            }
            Text(responseText)
                .font(.body)
                .frame(maxWidth: .infinity, alignment: .leading)
                .textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private var detailsView: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Details").font(.caption.bold())
            HStack(spacing: 6) {
                Image(systemName: axTrusted == true ? "checkmark.seal.fill"
                      : axTrusted == false ? "exclamationmark.triangle.fill" : "questionmark")
                    .foregroundStyle(axTrusted == true ? .green : (axTrusted == false ? .red : .secondary))
                Text(axTrusted == nil ? "Accessibility: Checking…"
                     : (axTrusted! ? "Accessibility: Trusted" : "Accessibility: Blocked"))
                    .font(.caption)
                Spacer(minLength: 0)
                Text(localAI.statusText)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            Text(localAI.detail)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(2)
            HStack(spacing: 8) {
                Button("Start LLM") { localAI.ensureRunning() }
                    .buttonStyle(.plain)
                    .font(.caption2)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.white.opacity(0.08), in: Capsule())
                Button("Test System Events") { runAccessibilityTest() }
                    .buttonStyle(.plain)
                    .font(.caption2)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.white.opacity(0.08), in: Capsule())
            }
            Text(axTestOutput)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .textSelection(.enabled)
            Text(worker.lastOutput)
                .font(.system(.caption, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            if let display = worker.lastDisplay {
                Text(display.rawJSON)
                    .font(.system(.caption2, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
    /// shows the system prompt the first time; false only reads current state.
    func refreshAccessibility(prompt: Bool) {
        let options: CFDictionary = prompt
            ? [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
            : [:] as CFDictionary
        let trusted = AXIsProcessTrustedWithOptions(options)
        axTrusted = trusted
        logAX("AXIsProcessTrustedWithOptions(prompt: \(prompt)) = \(trusted)")
        if prompt { logPythonOsascriptProbe() }
    }

    /// Drives System Events in-process via NSAppleScript (no osascript/python
    /// child). Requires the app itself to be Accessibility-trusted.
    func runAccessibilityTest() {
        let script = "tell application \"System Events\" to get name of first process"
        guard let scriptObj = NSAppleScript(source: script) else {
            axTestOutput = "System Events: failed to build AppleScript"
            logAX("NSAppleScript build failed")
            return
        }
        var errorDict: NSDictionary?
        let result = scriptObj.executeAndReturnError(&errorDict)
        if let errorDict {
            let desc = (errorDict as? NSError)?.localizedDescription ?? errorDict.description
            axTestOutput = "System Events FAILED: \(desc)"
            logAX("System Events test FAILED: \(desc)")
        } else {
            let value = result.stringValue ?? ""
            if value.isEmpty {
                axTestOutput = "System Events OK (no output)"
                logAX("System Events test OK (no output)")
            } else {
                axTestOutput = "System Events OK: \(value)"
                logAX("System Events test OK: \(value)")
            }
        }
        refreshAccessibility(prompt: false)
    }

    private func logAX(_ message: String) {
        let path = NSHomeDirectory() + "/omnivoice-ax-debug.log"
        let line = "\(ISO8601DateFormatter().string(from: Date()))  \(message)\n"
        guard let data = line.data(using: .utf8) else { return }
        let url = URL(fileURLWithPath: path)
        if !FileManager.default.fileExists(atPath: path) {
            try? data.write(to: url)
        } else if let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile()
            try? handle.write(contentsOf: data)
            try? handle.close()
        }
    }

    /// Runs the real app -> python3 -> osascript child chain (same interpreter
    /// the worker uses) and logs rc/out/err to the debug log. This reproduces
    /// the reported `-25211 osascript is not allowed assistive access` if the
    /// python child is the thing being denied, from the launched .app.
    private func logPythonOsascriptProbe() {
        let script = """
import subprocess
def run(label, script):
    r = subprocess.run(["osascript","-e",script], capture_output=True, text=True)
    print(f"[{label}] rc={r.returncode} out={r.stdout.strip()[:200]!r} err={r.stderr.strip()[:300]!r}")
run("SYSTEM-PROCESS-READ", 'tell application "System Events" to get name of first process')
run("APP-UI-READ", 'tell application "System Events" to get title of first window of first application process')
run("SAFE-CONTROL", 'tell application "System Events" to set frontmost of process "System Events" to true')
"""
        let p = Process()
        p.executableURL = URL(fileURLWithPath: pyPath)
        p.arguments = ["-c", script]
        p.currentDirectoryURL = URL(fileURLWithPath: workDir)
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = workDir
        p.environment = env
        let outPipe = Pipe(); let errPipe = Pipe()
        p.standardOutput = outPipe; p.standardError = errPipe
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try p.run()
                let out = String(data: outPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                let err = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                p.waitUntilExit()
                var msg = "python3->osascript probe:\n" + out
                if !err.isEmpty { msg += "\nERR: " + err }
                DispatchQueue.main.async { self.logAX(msg) }
            } catch {
                DispatchQueue.main.async { self.logAX("python probe launch error: \(error.localizedDescription)") }
            }
        }
    }

    var body: some View {
        ZStack {
            if isExpanded {
                expandedView
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
            } else {
                pillView
                    .transition(.opacity)
            }
        }
        .frame(width: isExpanded ? 460 : 280, height: isExpanded ? 620 : 44)
        .animation(.easeInOut(duration: 0.22), value: isExpanded)
        .onChange(of: isExpanded) { _, expanded in
            DispatchQueue.main.async { [self] in
                guard let window = NSApp.windows.first(where: { $0.isVisible }) else { return }
                configureHUDWindow(expanded: expanded, window: window, animate: true)
            }
        }
        .onAppear {
            NSApp.setActivationPolicy(.regular)
            NSApp.activate(ignoringOtherApps: true)
            refreshAccessibility(prompt: true)  // startup check (+ prompt once); logs to ~/omnivoice-ax-debug.log
            worker.start()  // persistent --stdio-json worker (survives pending state)
            localAI.checkStatus()  // health probe only; never launch llama-server at app open
            GlobalActions.shared.worker = worker
            AutomationAbortMonitor.shared.start()
            GlobalHotKeys.shared.register {
                AssistantVoice.shared.stop()
                isExpanded = true
                GlobalActions.shared.startMic()
            }
            installEscapeMonitor()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [self] in
                guard let window = NSApp.windows.first(where: { $0.isVisible }) else { return }
                configureHUDWindow(expanded: false, window: window, animate: false)
            }
        }
        .onDisappear {
            removeEscapeMonitor()
        }
        .onChange(of: worker.isRunning) { _, running in
            if running {
                setExpanded(true)
            } else if !worker.awaitingConfirmation,
                      commandText.trimmingCharacters(in: .whitespaces).isEmpty
                      || worker.lastDisplay?.isClarification != true {
                setExpanded(false)
            }
        }
        .onChange(of: worker.isListening) { _, listening in
            if listening { setExpanded(true) }
        }
        .onChange(of: commandText) { _, newValue in
            worker.clearPendingUI()
            if !newValue.trimmingCharacters(in: .whitespaces).isEmpty {
                setExpanded(true)
            }
        }
        .onChange(of: worker.awaitingConfirmation) { _, confirming in
            if confirming { setExpanded(true) }
        }
        .onChange(of: worker.lastDisplay?.rawJSON ?? "") { _, raw in
            if !raw.isEmpty { setExpanded(true) }
        }
    }

    func beginRegionSelection() {
        guard regionState.window == nil else { return }
        setExpanded(true)
        let frame = NSScreen.screens.reduce(CGRect.zero) { partial, screen in
            partial.union(screen.frame)
        }
        let state = regionState
        let window = RegionPickerWindow(origin: frame.origin, size: frame.size) { rect in
            let pickerWindow = state.window
            state.window = nil
            self.finishRegionSelection(rect, pickerWindow: pickerWindow)
        }
        state.window = window
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func finishRegionSelection(_ rect: CGRect, pickerWindow: NSWindow?) {
        // Hide the yellow selection chrome before capturing so it is not in
        // the screenshot, then run screencapture from its full system path.
        pickerWindow?.orderOut(nil)

        let primaryScreenHeight = NSScreen.main?.frame.height
            ?? NSScreen.screens.first?.frame.height
            ?? 0
        let rect = rect.standardized
        let x = Int(rect.minX)
        let y = Int(primaryScreenHeight - rect.maxY)
        let w = Int(rect.width)
        let h = Int(rect.height)
        guard primaryScreenHeight > 0, w >= 8, h >= 8 else { return }

        let imageURL = FileManager.default.temporaryDirectory.appendingPathComponent(
            "omnivoice-region-\(UUID().uuidString).png"
        )
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        process.arguments = [
            "-x",
            "-R\(x),\(y),\(w),\(h)",
            imageURL.path,
        ]
        let output = Pipe()
        let error = Pipe()
        process.standardOutput = output
        process.standardError = error

        DispatchQueue.global(qos: .userInitiated).async { [self] in
            do {
                try process.run()
                process.waitUntilExit()
                let errorText = String(
                    data: error.fileHandleForReading.readDataToEndOfFile(),
                    encoding: .utf8,
                ) ?? ""
                guard process.terminationStatus == 0,
                      FileManager.default.fileExists(atPath: imageURL.path)
                else {
                    DispatchQueue.main.async {
                        self.worker.showMessage("Region capture failed: \(errorText)")
                    }
                    return
                }
                let prompt = "Read all text in this region exactly, in reading order. If there is no text, reply exactly: No text found."
                DispatchQueue.main.async {
                    self.worker.send("__REGION__\t\(imageURL.path)\t\(prompt)")
                }
            } catch {
                DispatchQueue.main.async {
                    self.worker.showMessage(
                        "Region capture failed: \(error.localizedDescription)"
                    )
                }
            }
        }
    }

    func runTextCommand() {
        let cmd = commandText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cmd.isEmpty else { return }
        setExpanded(true)
        worker.sendNewCommand(cmd, mode: executionMode)  // clear stale confirmation before the new turn; the worker starts the LLM on demand
    }

    func runMicCapture() {
        // Barge-in and capture both live in the worker so the UI and global
        // hotkey share one code path.
        worker.startMic()
    }
}

final class OmniVoiceAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        AutomationAbortMonitor.shared.start()
        GlobalHotKeys.shared.register {
            AssistantVoice.shared.stop()
            GlobalActions.shared.startMic()
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        // Quit must leave no model/llama-server orphans: stop the local LLM,
        // then ask the Python worker to shut down WePM and terminate itself.
        LocalAI.shared.stop()
        GlobalActions.shared.worker?.shutdown()
    }
}

@main
struct OmniVoiceApp: App {
    @NSApplicationDelegateAdaptor(OmniVoiceAppDelegate.self) var appDelegate

    var body: some Scene {
        WindowGroup("OmniVoice") {
            ContentView()
        }
    }
}
