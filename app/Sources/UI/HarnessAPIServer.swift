import Darwin
import Foundation

// Lightweight local Unix-domain JSON-line API (`/tmp/vision-harness-api.sock`) so external
// benchmark scripts or CLI tools can drive VisionHarness.app's real engine directly without
// duplicating MLX models or inference loops.

let visionHarnessAPIPath = "/tmp/vision-harness-api.sock"

private func apiWriteAll(_ fd: Int32, _ data: Data) -> Bool {
    data.withUnsafeBytes { rawBuf in
        guard let base = rawBuf.baseAddress else { return true }
        var sent = 0
        while sent < data.count {
            let n = Darwin.write(fd, base.advanced(by: sent), data.count - sent)
            if n <= 0 { return false }
            sent += n
        }
        return true
    }
}

private func apiReadLine(_ fd: Int32) -> String? {
    var bytes: [UInt8] = []
    var ch: UInt8 = 0
    while true {
        let n = Darwin.read(fd, &ch, 1)
        if n <= 0 { return bytes.isEmpty ? nil : String(bytes: bytes, encoding: .utf8) }
        if ch == 0x0A { return String(bytes: bytes, encoding: .utf8) }
        bytes.append(ch)
    }
}

final class HarnessAPIServer {
    private let lock = NSLock()
    private var subscribers: [Int32] = []
    private var serverFD: Int32 = -1
    private weak var controller: HarnessController?

    init(controller: HarnessController) {
        self.controller = controller
    }

    func start() {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            guard let self else { return }
            unlink(visionHarnessAPIPath)
            let fd = socket(AF_UNIX, SOCK_STREAM, 0)
            guard fd >= 0 else { return }
            self.serverFD = fd

            var addr = sockaddr_un()
            addr.sun_family = sa_family_t(AF_UNIX)
            withUnsafeMutablePointer(to: &addr.sun_path.0) { ptr in
                visionHarnessAPIPath.withCString { cstr in _ = strcpy(ptr, cstr) }
            }
            let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
            let ok = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, addrLen) }
            }
            guard ok == 0, listen(fd, 8) == 0 else {
                close(fd)
                return
            }

            while true {
                let clientFD = accept(fd, nil, nil)
                if clientFD < 0 { break }
                self.addSubscriber(clientFD)
                DispatchQueue.global(qos: .userInitiated).async {
                    self.serve(clientFD)
                    self.removeSubscriber(clientFD)
                    close(clientFD)
                }
            }
        }
    }

    func stop() {
        if serverFD >= 0 {
            close(serverFD)
            serverFD = -1
        }
        lock.lock()
        let fds = subscribers
        subscribers.removeAll()
        lock.unlock()
        for fd in fds { close(fd) }
        unlink(visionHarnessAPIPath)
    }

    func broadcast(_ event: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: event) else { return }
        data.append(0x0A)
        lock.lock()
        let fds = subscribers
        lock.unlock()
        for fd in fds {
            _ = apiWriteAll(fd, data)
        }
    }

    private func addSubscriber(_ fd: Int32) {
        lock.lock()
        subscribers.append(fd)
        lock.unlock()
    }

    private func removeSubscriber(_ fd: Int32) {
        lock.lock()
        subscribers.removeAll { $0 == fd }
        lock.unlock()
    }

    private func send(_ fd: Int32, _ obj: [String: Any]) {
        guard var data = try? JSONSerialization.data(withJSONObject: obj) else { return }
        data.append(0x0A)
        _ = apiWriteAll(fd, data)
    }

    private func serve(_ fd: Int32) {
        while let line = apiReadLine(fd) {
            guard let data = line.data(using: .utf8),
                  let req = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let cmd = req["cmd"] as? String else {
                send(fd, ["event": "api_reply", "ok": false, "error": "invalid json"])
                continue
            }

            let sem = DispatchSemaphore(value: 0)
            var reply: [String: Any] = ["event": "api_reply", "ok": true]

            Task { @MainActor [weak self] in
                defer { sem.signal() }
                guard let ctrl = self?.controller else {
                    reply = ["event": "api_reply", "ok": false, "error": "controller unavailable"]
                    return
                }
                switch cmd {
                case "status":
                    reply = [
                        "event": "api_reply",
                        "ok": true,
                        "mode": ctrl.mode.rawValue,
                        "model": ctrl.activeModelID,
                        "loaded_model": ctrl.loadedModel as Any,
                        "is_running": ctrl.isRunning,
                        "is_arena_running": ctrl.isArenaRunning,
                        "ax_trusted": ctrl.accessibilityOK,
                        "screen_w": ctrl.bridge.screenW,
                        "screen_h": ctrl.bridge.screenH,
                    ]

                case "run":
                    let goal = req["goal"] as? String ?? ""
                    let modeStr = req["mode"] as? String ?? ctrl.mode.rawValue
                    let modelID = req["model"] as? String ?? ctrl.activeModelID
                    let think = req["think"] as? Bool ?? (modeStr == "react")
                    let maxSteps = req["max_steps"] as? Int ?? 0
                    let avoidRect = req["avoid_rect"] as? [Int]
                    let hideOverlay = req["hide_hud"] as? Bool ?? false
                    let ok = ctrl.runExternal(
                        goal: goal,
                        modeRaw: modeStr,
                        modelID: modelID,
                        think: think,
                        maxSteps: maxSteps,
                        avoidRect: avoidRect,
                        hideHUD: hideOverlay
                    )
                    reply = ["event": "api_reply", "ok": ok]

                case "stop":
                    ctrl.stopRun(reason: "API-Stopp")
                    reply = ["event": "api_reply", "ok": true]

                case "arena":
                    let action = req["action"] as? String ?? "start"
                    if action == "stop" {
                        ctrl.stopArena()
                        reply = ["event": "api_reply", "ok": true]
                    } else {
                        let dur = req["duration"] as? Double ?? 60.0
                        let seed = req["seed"] as? Int ?? 20_261_215
                        let pace = req["pace"] as? Double ?? 1.0
                        let avoid = req["avoid_rect"] as? [Int]
                        let theme = req["theme"] as? String ?? "dialogs"
                        let ok = ctrl.startArena(duration: dur, seed: seed, pace: pace, avoidRect: avoid, theme: theme)
                        reply = ["event": "api_reply", "ok": ok]
                    }

                default:
                    reply = ["event": "api_reply", "ok": false, "error": "unknown cmd: \(cmd)"]
                }
            }
            sem.wait()
            send(fd, reply)
        }
    }
}
