import AppKit
import CoreGraphics
import Foundation

// Hardware kill-switch (mouse at (0,0) or 2x Escape) and CGEvent / NSWorkspace input execution.

final class VisionFailsafe: @unchecked Sendable {
    private let lock = NSLock()
    private var _aborted = false
    private var lastEscTime: Double = -10
    private var escWasDown = false
    private let screenHeight: CGFloat
    var onAbort: (@Sendable () -> Void)?

    init(screenHeight: CGFloat) {
        self.screenHeight = screenHeight
    }

    func reset() {
        lock.lock()
        _aborted = false
        escWasDown = false
        lastEscTime = -10
        lock.unlock()
    }

    func recordEscape() {
        let now = ProcessInfo.processInfo.systemUptime
        var triggered = false
        lock.lock()
        let dt = now - lastEscTime
        if dt < 0.08 {
            // Debounce duplicate delivery from keyState poll + NSEvent monitor for the same press
            lock.unlock()
            return
        }
        if dt < 0.85 {
            if !_aborted { triggered = true }
            _aborted = true
        }
        lastEscTime = now
        lock.unlock()
        if triggered { onAbort?() }
    }

    /// Polls both top-left corner `(0, 0)` and physical Escape key rising edges via
    /// `CGEventSource.keyState` (works reliably across all macOS apps without Input Monitoring).
    func pollHardwareState() {
        let escDown = CGEventSource.keyState(.combinedSessionState, key: 53)
        var risingEdge = false
        lock.lock()
        if escDown && !escWasDown { risingEdge = true }
        escWasDown = escDown
        lock.unlock()
        if risingEdge { recordEscape() }
        _ = isAborted()
    }

    func isAborted() -> Bool {
        let loc = NSEvent.mouseLocation
        let topY = screenHeight - loc.y
        var triggered = false
        if loc.x <= 6 && topY <= 6 {
            lock.lock()
            if !_aborted { triggered = true }
            _aborted = true
            lock.unlock()
        }
        if triggered { onAbort?() }
        lock.lock()
        defer { lock.unlock() }
        return _aborted
    }
}

enum VisionInput {
    static let keyCodes: [String: CGKeyCode] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
        "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
        "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
        "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36,
        "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43,
        "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50,
        "delete": 51, "backspace": 51, "escape": 53, "esc": 53,
        "left": 123, "right": 124, "down": 125, "up": 126,
    ]

    static let modifierKeyCodes: [(CGEventFlags, CGKeyCode)] = [
        (.maskCommand, 55),
        (.maskShift, 56),
        (.maskAlternate, 58),
        (.maskControl, 59),
    ]

    static let germanAppAliases: [String: String] = [
        "notizen": "Notes",
        "rechner": "Calculator",
        "kalender": "Calendar",
        "einstellungen": "System Settings",
        "systemeinstellungen": "System Settings",
        "nachrichten": "Messages",
        "karten": "Maps",
        "fotos": "Photos",
        "erinnerungen": "Reminders",
        "vorschau": "Preview",
        "musik": "Music",
        "kontakte": "Contacts",
        "bücher": "Books",
        "aktivitätsanzeige": "Activity Monitor",
    ]

    @discardableResult
    static func openApp(_ name: String) -> (Bool, String) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolved = germanAppAliases[trimmed.lowercased()] ?? trimmed
        let candidates = resolved == trimmed ? [trimmed] : [resolved, trimmed]

        for appName in candidates {
            let searchPaths = [
                "/System/Applications/\(appName).app",
                "/Applications/\(appName).app",
                "/System/Applications/Utilities/\(appName).app",
                NSHomeDirectory() + "/Applications/\(appName).app",
            ]
            if let path = searchPaths.first(where: { FileManager.default.fileExists(atPath: $0) }) {
                let url = URL(fileURLWithPath: path)
                let cfg = NSWorkspace.OpenConfiguration()
                cfg.activates = true
                cfg.createsNewApplicationInstance = false
                let sem = DispatchSemaphore(value: 0)
                var openedApp: NSRunningApplication?
                var openErr: Error?
                NSWorkspace.shared.openApplication(at: url, configuration: cfg) { app, err in
                    openedApp = app
                    openErr = err
                    sem.signal()
                }
                _ = sem.wait(timeout: .now() + 3.0)
                if let app = openedApp {
                    _ = app.activate(options: [.activateAllWindows])
                    usleep(250_000)
                    let front = NSWorkspace.shared.frontmostApplication?.localizedName ?? "unknown"
                    return (true, "launched \(path), frontmost=\(front)")
                }
                if let openErr {
                    return (false, "NSWorkspace error: \(openErr.localizedDescription)")
                }
            }
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        proc.arguments = ["-a", resolved]
        do {
            try proc.run()
            proc.waitUntilExit()
            usleep(250_000)
            let front = NSWorkspace.shared.frontmostApplication?.localizedName ?? "unknown"
            return (proc.terminationStatus == 0, "open -a \(resolved) rc=\(proc.terminationStatus), frontmost=\(front)")
        } catch {
            return (false, error.localizedDescription)
        }
    }

    static func click(x: Double, y: Double, button: String, count: Int, screenH: Double, overlay: DesktopOverlay? = nil) {
        let src = CGEventSource(stateID: .hidSystemState)
        let target = CGPoint(x: x, y: y)
        let isRight = (button == "right")
        let downType: CGEventType = isRight ? .rightMouseDown : .leftMouseDown
        let upType: CGEventType = isRight ? .rightMouseUp : .leftMouseUp
        let mouseBtn: CGMouseButton = isRight ? .right : .left

        let curAppKit = NSEvent.mouseLocation
        let start = CGPoint(x: curAppKit.x, y: screenH - curAppKit.y)
        let dx = target.x - start.x
        let dy = target.y - start.y
        let dist = hypot(dx, dy)
        // Adaptive 166 Hz smooth cubic ease-in-out glide along a subtle quadratic Bezier arc
        // (~42–108 ms total) so cursor motion feels natural while minimizing click lag on moving targets.
        let steps = max(7, min(18, Int(round(dist / 70.0)) + 7))
        let nx = dist > 1 ? (-dy / dist) : 0
        let ny = dist > 1 ? (dx / dist) : 0
        let arc = min(18.0, dist * 0.045)
        let ctrl = CGPoint(
            x: (start.x + target.x) * 0.5 + nx * arc,
            y: (start.y + target.y) * 0.5 + ny * arc
        )
        for i in 1...steps {
            let t = Double(i) / Double(steps)
            // Smooth cubic ease-in-out (gentle acceleration, crisp dead-stop landing on target)
            let ease = t < 0.5 ? (4.0 * t * t * t) : (1.0 - pow(-2.0 * t + 2.0, 3.0) / 2.0)
            let omt = 1.0 - ease
            let cur = CGPoint(
                x: omt * omt * start.x + 2.0 * omt * ease * ctrl.x + ease * ease * target.x,
                y: omt * omt * start.y + 2.0 * omt * ease * ctrl.y + ease * ease * target.y
            )
            CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: cur, mouseButton: .left)?
                .post(tap: .cghidEventTap)
            if let overlay {
                DispatchQueue.main.async { overlay.movePointer(to: cur) }
            }
            usleep(6_000)
        }
        // Final exact landing event on target pixel before mouseDown
        CGEvent(mouseEventSource: src, mouseType: .mouseMoved, mouseCursorPosition: target, mouseButton: .left)?
            .post(tap: .cghidEventTap)
        if let overlay {
            DispatchQueue.main.async { overlay.pulseClick(at: target) }
        }
        usleep(8_000)
        for clickState in 1...max(1, count) {
            if let down = CGEvent(mouseEventSource: src, mouseType: downType, mouseCursorPosition: target, mouseButton: mouseBtn),
               let up = CGEvent(mouseEventSource: src, mouseType: upType, mouseCursorPosition: target, mouseButton: mouseBtn) {
                down.setIntegerValueField(.mouseEventClickState, value: Int64(clickState))
                up.setIntegerValueField(.mouseEventClickState, value: Int64(clickState))
                down.post(tap: .cghidEventTap)
                usleep(20_000)
                up.post(tap: .cghidEventTap)
                if clickState < count { usleep(30_000) }
            }
        }
    }

    static func typeText(_ text: String, enter: Bool) {
        let src = CGEventSource(stateID: .hidSystemState)
        // Send one character per CGEvent so apps that inspect `event.characters.first`
        // (e.g. macOS Calculator, custom Cocoa responders) receive every character reliably.
        for ch in text {
            let units = Array(String(ch).utf16)
            if let down = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true),
               let up = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: false) {
                down.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
                up.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
                down.post(tap: .cghidEventTap)
                usleep(10_000)
                up.post(tap: .cghidEventTap)
                usleep(12_000)
            }
        }
        if enter {
            usleep(40_000)
            pressKey(combo: "return")
        }
    }

    static func pressKey(combo: String) {
        let src = CGEventSource(stateID: .hidSystemState)
        let parts = combo.lowercased().split(separator: "+").map { $0.trimmingCharacters(in: .whitespaces) }
        var flags: CGEventFlags = []
        var keyName: String?
        for p in parts {
            switch p {
            case "cmd", "command", "meta", "super": flags.insert(.maskCommand)
            case "shift": flags.insert(.maskShift)
            case "alt", "opt", "option": flags.insert(.maskAlternate)
            case "ctrl", "control": flags.insert(.maskControl)
            default: keyName = p
            }
        }
        guard let name = keyName, let code = keyCodes[name] else { return }

        let activeMods = modifierKeyCodes.filter { flags.contains($0.0) }
        for (_, modCode) in activeMods {
            if let md = CGEvent(keyboardEventSource: src, virtualKey: modCode, keyDown: true) {
                md.flags = flags
                md.post(tap: .cghidEventTap)
            }
            usleep(12_000)
        }
        if let down = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: true),
           let up = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: false) {
            down.flags = flags
            up.flags = flags
            down.post(tap: .cghidEventTap)
            usleep(32_000)
            up.post(tap: .cghidEventTap)
        }
        usleep(12_000)
        for (_, modCode) in activeMods.reversed() {
            if let mu = CGEvent(keyboardEventSource: src, virtualKey: modCode, keyDown: false) {
                mu.post(tap: .cghidEventTap)
            }
            usleep(10_000)
        }
    }

    static func scroll(dy: Int32) {
        let src = CGEventSource(stateID: .hidSystemState)
        CGEvent(scrollWheelEvent2Source: src, units: .line, wheelCount: 1, wheel1: dy, wheel2: 0, wheel3: 0)?
            .post(tap: .cghidEventTap)
    }
}
