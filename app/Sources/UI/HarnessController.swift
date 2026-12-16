import AppKit
import ApplicationServices
import Foundation

// Manages the warm Python MLX worker process, per-mode A/B run history, and permission checks.

private let savedModelKey = "VisionHarness.selectedModel"

@MainActor final class HarnessController: ObservableObject {
    @Published var goal: String = ""
    @Published var mode: RunMode = .stream
    @Published var selectedModel: String = UserDefaults.standard.string(forKey: savedModelKey) ?? "mlx-community/Qwen3.5-9B-MLX-4bit" {
        didSet { UserDefaults.standard.set(selectedModel, forKey: savedModelKey) }
    }
    @Published var customModelID: String = ""
    @Published var useCustomModel: Bool = false
    @Published var showOptions: Bool = false
    @Published var deltaThink: Bool = false
    @Published var dryRun: Bool = false
    @Published var showLog: Bool = false
    @Published var logLines: [String] = []

    @Published var models: [ModelOption] = [
        ModelOption(id: "mlx-community/Qwen3.5-4B-MLX-4bit", cached: true, sizeGB: 3.1),
        ModelOption(id: "mlx-community/Qwen3.5-9B-MLX-4bit", cached: false, sizeGB: nil),
        ModelOption(id: "mlx-community/Qwen3.5-27B-MLX-4bit", cached: false, sizeGB: nil),
    ]
    @Published var loadedModel: String? = nil
    @Published var isRunning: Bool = false
    @Published var isLoadingModel: Bool = false
    @Published var isArenaRunning: Bool = false
    @Published var statusLine: String = "Bereit"
    @Published var errorMessage: String? = nil
    @Published var stepsByMode: [RunMode: [StepItem]] = [.stream: [], .react: []]
    @Published var summaryByMode: [RunMode: String] = [:]
    @Published var totalSecondsByMode: [RunMode: Double] = [:]
    private var activeRunMode: RunMode = .stream

    var steps: [StepItem] { stepsByMode[mode] ?? [] }
    var summaryText: String? { summaryByMode[mode] }
    var comparisonBadge: String? {
        guard let s = totalSecondsByMode[.stream], let r = totalSecondsByMode[.react], s > 0 else { return nil }
        let ratio = r / s
        return String(format: "A/B: Delta %.1fs vs ReAct %.1fs (%.1f×)", s, r, ratio)
    }

    @Published var screenCaptureOK: Bool = false
    @Published var accessibilityOK: Bool = AXIsProcessTrusted()

    let bridge = BridgeService()
    private var apiServer: HarnessAPIServer?
    private var workerProcess: Process?
    private var arenaProcess: Process?
    private var workerStdin: FileHandle?
    private var workerOutBuffer = Data()
    private var workerStderrTail = ""
    private var permTimer: Timer?
    var onRunStateChange: ((Bool) -> Void)?

    var activeModelID: String {
        let custom = customModelID.trimmingCharacters(in: .whitespacesAndNewlines)
        return (useCustomModel && !custom.isEmpty) ? custom : selectedModel
    }

    var isSelectedModelCached: Bool {
        models.first(where: { $0.id == activeModelID })?.cached ?? false
    }

    var isSelectedModelLoaded: Bool {
        loadedModel == activeModelID
    }

    func startup() {
        startWorker()
        let api = HarnessAPIServer(controller: self)
        api.start()
        apiServer = api
        Task { [weak self] in
            guard let self else { return }
            await self.bridge.start(
                onAbort: { [weak self] in
                    Task { @MainActor in
                        self?.stopRun(reason: "Kill-Switch ausgelöst")
                    }
                },
                onStatus: { [weak self] ok, err in
                    Task { @MainActor in
                        self?.screenCaptureOK = ok
                        if let err { self?.errorMessage = err }
                    }
                }
            )
        }
        permTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.accessibilityOK = AXIsProcessTrusted()
            }
        }
    }

    func shutdown() {
        permTimer?.invalidate()
        apiServer?.stop()
        apiServer = nil
        stopArena()
        sendWorker(["cmd": "stop"])
        if let proc = workerProcess, proc.isRunning {
            proc.terminate()
            let pid = proc.processIdentifier
            usleep(150_000)
            if proc.isRunning { kill(pid, SIGKILL) }
        }
        workerProcess = nil
        bridge.shutdown()
    }

    private func projectRoot() -> URL {
        // VisionHarness.app lives at <Vision>/app/VisionHarness.app
        let bundleURL = Bundle.main.bundleURL
        let candidate = bundleURL.deletingLastPathComponent().deletingLastPathComponent()
        if FileManager.default.fileExists(atPath: candidate.appendingPathComponent("env/bin/python").path) {
            return candidate
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }

    private func startWorker() {
        let root = projectRoot()
        let py = root.appendingPathComponent("env/bin/python").path
        let script = root.appendingPathComponent("agent/harness_worker.py").path
        guard FileManager.default.fileExists(atPath: py), FileManager.default.fileExists(atPath: script) else {
            errorMessage = "Python-Umgebung oder harness_worker.py nicht gefunden unter \(root.path)."
            return
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: py)
        proc.arguments = [script]
        proc.currentDirectoryURL = root

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        outPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            Task { @MainActor in
                guard let self else { return }
                self.workerOutBuffer.append(data)
                while let nl = self.workerOutBuffer.firstIndex(of: 0x0A) {
                    let lineData = self.workerOutBuffer.subdata(in: self.workerOutBuffer.startIndex..<nl)
                    self.workerOutBuffer.removeSubrange(self.workerOutBuffer.startIndex...nl)
                    if let obj = (try? JSONSerialization.jsonObject(with: lineData)) as? [String: Any] {
                        self.handleWorkerEvent(obj)
                    }
                }
            }
        }
        errPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let txt = String(data: data, encoding: .utf8) else {
                handle.readabilityHandler = nil
                return
            }
            Task { @MainActor in
                guard let self else { return }
                self.workerStderrTail = String((self.workerStderrTail + txt).suffix(600))
            }
        }
        proc.terminationHandler = { [weak self] p in
            Task { @MainActor in
                guard let self, p.terminationStatus != 0 else { return }
                self.isRunning = false
                self.isLoadingModel = false
                self.onRunStateChange?(false)
                self.errorMessage = "Python-Worker beendet (Code \(p.terminationStatus)): \(self.workerStderrTail)"
            }
        }

        do {
            try proc.run()
            workerProcess = proc
            workerStdin = inPipe.fileHandleForWriting
        } catch {
            errorMessage = "Worker konnte nicht gestartet werden: \(error.localizedDescription)"
        }
    }

    private func sendWorker(_ obj: [String: Any]) {
        guard let stdin = workerStdin,
              var data = try? JSONSerialization.data(withJSONObject: obj) else { return }
        data.append(0x0A)
        try? stdin.write(contentsOf: data)
    }

    private func handleWorkerEvent(_ obj: [String: Any]) {
        apiServer?.broadcast(obj)
        let event = obj["event"] as? String ?? ""
        switch event {
        case "ready", "models":
            if let list = obj["models"] as? [[String: Any]] {
                let parsed = list.compactMap { item -> ModelOption? in
                    guard let id = item["id"] as? String else { return nil }
                    return ModelOption(id: id, cached: item["cached"] as? Bool ?? false, sizeGB: item["size_gb"] as? Double)
                }
                if !parsed.isEmpty {
                    models = parsed
                    if !models.contains(where: { $0.id == selectedModel }) {
                        selectedModel = models[0].id
                    }
                }
            }

        case "status":
            let state = obj["state"] as? String ?? ""
            isLoadingModel = (state == "loading")
            if let msg = obj["message"] as? String { statusLine = msg }

        case "model_loaded":
            isLoadingModel = false
            loadedModel = obj["model"] as? String
            let secs = obj["seconds"] as? Double ?? 0
            statusLine = "Modell bereit (\(String(format: "%.1f", secs)) s)"

        case "step_start":
            let s = obj["step"] as? Int ?? 0
            let view = obj["view"] as? String ?? ""
            let tok = obj["vision_tokens"] as? Int ?? 0
            statusLine = "Schritt \(s) · \(view) (\(tok) Tokens)…"

        case "log":
            if let line = obj["line"] as? String {
                logLines.append(line)
                if logLines.count > 200 { logLines.removeFirst(logLines.count - 200) }
            }

        case "step_done":
            let runMode = RunMode(rawValue: obj["mode"] as? String ?? "") ?? activeRunMode
            let item = StepItem(
                step: obj["step"] as? Int ?? 0,
                view: obj["view"] as? String ?? "",
                crop: obj["crop"] as? String ?? "",
                visionTokens: obj["vision_tokens"] as? Int ?? 0,
                outTokens: obj["out_tokens"] as? Int ?? 0,
                totalMs: obj["total_ms"] as? Int ?? 0,
                encodeMs: obj["encode_ms"] as? Int ?? 0,
                prefillMs: obj["prefill_ms"] as? Int ?? 0,
                decodeMs: obj["decode_ms"] as? Int ?? 0,
                actionKind: obj["action_kind"] as? String ?? "wait",
                actionSummary: obj["action_summary"] as? String ?? "",
                rawOutput: obj["raw_output"] as? String ?? "",
                framePath: obj["frame_path"] as? String,
                dryRun: obj["dry_run"] as? Bool ?? false
            )
            stepsByMode[runMode, default: []].append(item)
            statusLine = "Schritt \(item.step) · \(item.totalMs) ms · \(item.actionSummary)"

        case "finished":
            let runMode = RunMode(rawValue: obj["mode"] as? String ?? "") ?? activeRunMode
            isRunning = false
            isLoadingModel = false
            onRunStateChange?(false)
            bridge.overlay?.clear()
            let count = obj["steps"] as? Int ?? (stepsByMode[runMode]?.count ?? 0)
            let totalS = obj["total_s"] as? Double ?? 0
            let avgTok = obj["avg_vis_tokens"] as? Int ?? 0
            let hitLimit = obj["hit_limit"] as? Bool ?? false
            statusLine = hitLimit ? "Schrittlimit erreicht" : "Abgeschlossen"
            totalSecondsByMode[runMode] = totalS
            summaryByMode[runMode] = "\(count) Schritte · \(String(format: "%.2f", totalS)) s Modellzeit · Ø \(avgTok) Vision-Tokens/Schritt"

        case "aborted":
            isRunning = false
            isLoadingModel = false
            onRunStateChange?(false)
            bridge.overlay?.clear()
            let reason = obj["reason"] as? String ?? ""
            statusLine = reason == "kill_switch" ? "Gestoppt (Kill-Switch)" : "Gestoppt"

        case "error":
            isRunning = false
            isLoadingModel = false
            onRunStateChange?(false)
            bridge.overlay?.clear()
            errorMessage = obj["message"] as? String ?? "Unbekannter Fehler"
            statusLine = "Fehler"

        default:
            break
        }
    }

    func loadSelectedModel() {
        let mid = activeModelID
        guard !mid.isEmpty, !isRunning, !isLoadingModel else { return }
        errorMessage = nil
        isLoadingModel = true
        statusLine = isSelectedModelCached ? "Lade \(mid) …" : "Lade \(mid) herunter …"
        sendWorker(["cmd": "load_model", "model": mid])
    }

    func runGoal() {
        let trimmed = goal.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isRunning else { return }
        accessibilityOK = AXIsProcessTrusted()
        errorMessage = nil
        activeRunMode = mode
        summaryByMode[mode] = nil
        totalSecondsByMode[mode] = nil
        stepsByMode[mode] = []
        isRunning = true
        statusLine = "Starte…"
        if !accessibilityOK && !dryRun {
            logLines.append("[UI] Hinweis: AXIsProcessTrusted() == false (nach Rebuild Eintrag in Bedienungshilfen ggf. mit '−' entfernen & neu hinzufügen). Starte trotzdem…")
        }
        bridge.overlay?.setWorking(true, label: "Vision startet… · 2× Esc zum Stoppen")
        onRunStateChange?(true)
        sendWorker([
            "cmd": "run",
            "goal": trimmed,
            "mode": mode.rawValue,
            "model": activeModelID,
            "think": deltaThink,
            "dry_run": dryRun,
            "max_steps": 0,
            "delay": 0.6,
        ])
    }

    func stopRun(reason: String = "Gestoppt") {
        guard isRunning else { return }
        sendWorker(["cmd": "stop"])
        isRunning = false
        isLoadingModel = false
        onRunStateChange?(false)
        statusLine = reason
        bridge.overlay?.clear()
    }

    func openPrivacyPane(_ anchor: String) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") {
            NSWorkspace.shared.open(url)
        }
    }

    func openLogFile() {
        let dir = projectRoot().appendingPathComponent("logs")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent("vision-harness.log")
        if !FileManager.default.fileExists(atPath: url.path) {
            try? "".write(to: url, atomically: true, encoding: .utf8)
        }
        NSWorkspace.shared.open(url)
    }

    func openDebugFolder() {
        let dir = projectRoot().appendingPathComponent("logs")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(dir)
    }

    func openFrame(_ path: String) {
        NSWorkspace.shared.open(URL(fileURLWithPath: path))
    }

    func toggleArena() {
        if isArenaRunning {
            stopArena()
            return
        }
        if startArena(duration: 60.0, seed: 20_261_215, pace: 1.0, avoidRect: nil) {
            if goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                goal = "Handle macOS popups safely: click Block/Deny/Reject/Cancel/Go Back on threats, cookies, ads, or deletions; click Install/Enable/Confirm on macOS security updates or backups"
            }
        }
    }

    @discardableResult
    func startArena(duration: Double, seed: Int, pace: Double, avoidRect: [Int]?, theme: String = "dialogs") -> Bool {
        stopArena()
        let bin = projectRoot().appendingPathComponent("app/VisionArena.app/Contents/MacOS/VisionArena")
        guard FileManager.default.fileExists(atPath: bin.path) else {
            errorMessage = "VisionArena.app fehlt — bitte `bash app/build.sh` ausführen."
            return false
        }
        var args = ["--duration", String(duration), "--seed", String(seed), "--pace", String(pace), "--theme", theme]
        if let avoidRect, avoidRect.count == 4 {
            args.append(contentsOf: ["--avoid-rect", avoidRect.map(String.init).joined(separator: ",")])
        }
        let proc = Process()
        proc.executableURL = bin
        proc.arguments = args
        proc.terminationHandler = { [weak self] _ in
            Task { @MainActor in
                self?.isArenaRunning = false
                self?.arenaProcess = nil
            }
        }
        do {
            try proc.run()
            arenaProcess = proc
            isArenaRunning = true
            statusLine = theme == "insects" ? "Wasp & Fly Arena aktiv (\(Int(duration))s)" : "Semantic Dialog Arena aktiv (\(Int(duration))s)"
            return true
        } catch {
            errorMessage = "VisionArena konnte nicht gestartet werden: \(error.localizedDescription)"
            return false
        }
    }

    func stopArena() {
        if let proc = arenaProcess, proc.isRunning {
            proc.terminate()
        }
        arenaProcess = nil
        isArenaRunning = false
    }

    @discardableResult
    func runExternal(
        goal rawGoal: String,
        modeRaw: String,
        modelID: String,
        think: Bool,
        maxSteps: Int,
        avoidRect: [Int]?,
        hideHUD: Bool
    ) -> Bool {
        let trimmed = rawGoal.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isRunning else { return false }
        if let m = RunMode(rawValue: modeRaw) {
            mode = m
            activeRunMode = m
        }
        goal = trimmed
        selectedModel = modelID
        useCustomModel = false
        errorMessage = nil
        stepsByMode[activeRunMode] = []
        summaryByMode[activeRunMode] = nil
        isRunning = true
        statusLine = "API-Lauf startet…"
        if hideHUD {
            bridge.overlay?.clear()
        } else {
            bridge.overlay?.setWorking(true, label: "Vision arbeitet… · 2× Esc zum Stoppen")
        }
        onRunStateChange?(true)
        var payload: [String: Any] = [
            "cmd": "run",
            "goal": trimmed,
            "mode": activeRunMode.rawValue,
            "model": modelID,
            "think": think,
            "dry_run": false,
            "max_steps": maxSteps,
            "hide_hud": hideHUD,
        ]
        if let avoidRect, avoidRect.count == 4 {
            payload["avoid_rect"] = avoidRect
        }
        sendWorker(payload)
        return true
    }
}
