import AppKit
import ApplicationServices
import Darwin
import Foundation

// Unix domain socket server bridging VisionHarness.app with the Python MLX worker.

private func writeAll(_ fd: Int32, _ data: Data) -> Bool {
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

private func sendJSON(_ fd: Int32, _ obj: [String: Any], payload: Data? = nil) -> Bool {
    guard var data = try? JSONSerialization.data(withJSONObject: obj) else { return false }
    data.append(0x0A)
    if !writeAll(fd, data) { return false }
    if let payload, !payload.isEmpty { return writeAll(fd, payload) }
    return true
}

private func readLine(_ fd: Int32) -> String? {
    var bytes: [UInt8] = []
    var ch: UInt8 = 0
    while true {
        let n = Darwin.read(fd, &ch, 1)
        if n <= 0 { return bytes.isEmpty ? nil : String(bytes: bytes, encoding: .utf8) }
        if ch == 0x0A { return String(bytes: bytes, encoding: .utf8) }
        bytes.append(ch)
    }
}

func startSocketServer(
    store: VisionFrameStore,
    failsafe: VisionFailsafe,
    overlay: DesktopOverlay,
    screenW: Int,
    screenH: Int,
    scale: Double
) {
    DispatchQueue.global(qos: .userInteractive).async {
        unlink(visionSocketPath)
        let serverFD = socket(AF_UNIX, SOCK_STREAM, 0)
        guard serverFD >= 0 else { return }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutablePointer(to: &addr.sun_path.0) { ptr in
            visionSocketPath.withCString { cstr in _ = strcpy(ptr, cstr) }
        }
        let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
        let ok = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(serverFD, $0, addrLen) }
        }
        guard ok == 0, listen(serverFD, 8) == 0 else { return }

        while true {
            let clientFD = accept(serverFD, nil, nil)
            if clientFD < 0 { continue }
            DispatchQueue.global(qos: .userInteractive).async {
                serveClient(fd: clientFD, store: store, failsafe: failsafe, overlay: overlay,
                            screenW: screenW, screenH: screenH, scale: scale)
                close(clientFD)
            }
        }
    }
}

private func frontmostWindowRect(screenW: Int, screenH: Int) -> [Int]? {
    guard let app = NSWorkspace.shared.frontmostApplication else { return nil }
    let pid = app.processIdentifier
    if pid == getpid() { return nil }
    guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
        return nil
    }
    for win in list {
        guard let ownerPID = win[kCGWindowOwnerPID as String] as? Int32, ownerPID == pid,
              let layer = win[kCGWindowLayer as String] as? Int, layer == 0,
              let boundsDict = win[kCGWindowBounds as String] as? NSDictionary,
              let rect = CGRect(dictionaryRepresentation: boundsDict) else { continue }
        let clamped = rect.intersection(CGRect(x: 0, y: 0, width: screenW, height: screenH))
        if clamped.width >= 80 && clamped.height >= 80 {
            return [Int(clamped.minX), Int(clamped.minY), Int(clamped.width), Int(clamped.height)]
        }
    }
    return nil
}

private func serveClient(
    fd: Int32,
    store: VisionFrameStore,
    failsafe: VisionFailsafe,
    overlay: DesktopOverlay,
    screenW: Int,
    screenH: Int,
    scale: Double
) {
    while let line = readLine(fd) {
        guard let data = line.data(using: .utf8),
              let req = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cmd = req["cmd"] as? String else {
            _ = sendJSON(fd, ["ok": false, "error": "invalid json"])
            continue
        }

        if cmd == "reset_failsafe" {
            failsafe.reset()
            _ = sendJSON(fd, ["ok": true])
            continue
        }

        let aborted = failsafe.isAborted()

        switch cmd {
        case "info":
            let screensDesc = NSScreen.screens.map { "\($0.localizedName):\(Int($0.frame.origin.x)),\(Int($0.frame.origin.y)) \(Int($0.frame.width))x\(Int($0.frame.height))" }
            let front = NSWorkspace.shared.frontmostApplication?.localizedName ?? "unknown"
            let fw: Any = frontmostWindowRect(screenW: screenW, screenH: screenH) ?? NSNull()
            _ = sendJSON(fd, [
                "ok": true, "w": screenW, "h": screenH, "scale": scale,
                "ax_trusted": AXIsProcessTrusted(), "aborted": aborted,
                "frontmost": front, "frontmost_window": fw, "screens": screensDesc,
            ])

        case "reset_dirty":
            store.resetDirty()
            _ = sendJSON(fd, ["ok": true, "aborted": aborted])

        case "grab":
            let waitMs = req["wait_dirty_ms"] as? Int ?? 0
            let snap = store.grab(waitDirtyMs: waitMs)
            var resp: [String: Any] = [
                "ok": !snap.rgb.isEmpty,
                "w": snap.width,
                "h": snap.height,
                "raw_bytes": snap.rgb.count,
                "aborted": failsafe.isAborted(),
            ]
            if let d = snap.dirtyUnion {
                resp["dirty"] = [Int(d.minX), Int(d.minY), Int(d.width), Int(d.height)]
                resp["dirty_area_ratio"] = Double(d.width * d.height) / Double(max(1, snap.width * snap.height))
            } else {
                resp["dirty"] = NSNull()
                resp["dirty_area_ratio"] = 0.0
            }
            if !sendJSON(fd, resp, payload: snap.rgb) { return }

        case "open_app":
            if aborted { _ = sendJSON(fd, ["ok": false, "aborted": true]); continue }
            let name = req["app"] as? String ?? ""
            let (launched, detail) = VisionInput.openApp(name)
            store.markPostAction()
            _ = sendJSON(fd, ["ok": launched, "detail": detail, "aborted": failsafe.isAborted()])

        case "click":
            if aborted { _ = sendJSON(fd, ["ok": false, "aborted": true]); continue }
            VisionInput.click(
                x: req["x"] as? Double ?? 0,
                y: req["y"] as? Double ?? 0,
                button: req["button"] as? String ?? "left",
                count: req["count"] as? Int ?? 1,
                screenH: Double(screenH),
                overlay: overlay
            )
            usleep(45_000)
            store.markPostAction()
            let cur = NSEvent.mouseLocation
            let front = NSWorkspace.shared.frontmostApplication?.localizedName ?? "unknown"
            _ = sendJSON(fd, [
                "ok": true,
                "cursor_after": [Int(cur.x), Int(Double(screenH) - cur.y)],
                "frontmost": front,
                "aborted": failsafe.isAborted(),
            ])

        case "type":
            if aborted { _ = sendJSON(fd, ["ok": false, "aborted": true]); continue }
            VisionInput.typeText(req["text"] as? String ?? "", enter: req["enter"] as? Bool ?? false)
            usleep(45_000)
            store.markPostAction()
            let front = NSWorkspace.shared.frontmostApplication?.localizedName ?? "unknown"
            _ = sendJSON(fd, ["ok": true, "frontmost": front, "aborted": failsafe.isAborted()])

        case "key":
            if aborted { _ = sendJSON(fd, ["ok": false, "aborted": true]); continue }
            VisionInput.pressKey(combo: req["combo"] as? String ?? "")
            usleep(45_000)
            store.markPostAction()
            let front = NSWorkspace.shared.frontmostApplication?.localizedName ?? "unknown"
            _ = sendJSON(fd, ["ok": true, "frontmost": front, "aborted": failsafe.isAborted()])

        case "scroll":
            if aborted { _ = sendJSON(fd, ["ok": false, "aborted": true]); continue }
            VisionInput.scroll(dy: Int32(req["dy"] as? Int ?? -5))
            usleep(45_000)
            store.markPostAction()
            _ = sendJSON(fd, ["ok": true, "aborted": failsafe.isAborted()])

        case "hud":
            let label = req["status"] as? String
            let accentRed = req["accent_red"] as? Bool ?? false
            var rect: CGRect? = nil
            if let arr = req["rect"] as? [Double], arr.count == 4 {
                rect = CGRect(x: arr[0], y: arr[1], width: arr[2], height: arr[3])
            }
            var pt: CGPoint? = nil
            if let arr = req["point"] as? [Double], arr.count == 2 {
                pt = CGPoint(x: arr[0], y: arr[1])
            }
            DispatchQueue.main.async {
                overlay.update(label: label, rect: rect, point: pt, accentRed: accentRed)
            }
            _ = sendJSON(fd, ["ok": true, "aborted": aborted])

        default:
            _ = sendJSON(fd, ["ok": false, "error": "unknown cmd"])
        }
    }
}
