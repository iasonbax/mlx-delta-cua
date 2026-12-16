import AppKit
import SwiftUI

// @main Menu Bar AppDelegate + borderless floating Spotlight-style CommandPanel.

final class CommandPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }

    override func mouseDown(with event: NSEvent) {
        performDrag(with: event)
    }
}

@main
final class VisionHarnessApp: NSObject, NSApplicationDelegate {
    private var controller: HarnessController!
    private var panel: CommandPanel!
    private var statusItem: NSStatusItem!
    private var contextMenu: NSMenu!
    private var currentHeight: CGFloat = 112
    private var hasPositionedOnce = false

    static func main() {
        let app = NSApplication.shared
        let delegate = VisionHarnessApp()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        controller = HarnessController()
        controller.startup()

        setupMenuBar()
        setupFloatingPanel()
        showPanel(reposition: true)
    }

    func applicationWillTerminate(_ notification: Notification) {
        controller.shutdown()
    }

    @MainActor private func setupFloatingPanel() {
        let rootView = HarnessView(
            controller: controller,
            onHeightChange: { [weak self] h in
                self?.resizePanel(to: h)
            },
            onHide: { [weak self] in
                self?.hidePanel()
            },
            onQuit: {
                NSApp.terminate(nil)
            }
        )
        let hosting = NSHostingView(rootView: rootView)
        panel = CommandPanel(
            contentRect: NSRect(x: 0, y: 0, width: 580, height: currentHeight),
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        panel.level = .floating
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isMovable = true
        panel.isMovableByWindowBackground = true
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.contentView = hosting

        // Auto-hide command overlay on Send so the glowing blue screen border + bottom pill take over,
        // then smoothly bring the overlay back when the task completes or stops.
        controller.onRunStateChange = { [weak self] running in
            guard let self else { return }
            if running {
                self.hidePanel()
            } else {
                self.showPanel(reposition: false)
            }
        }
    }

    @MainActor private func resizePanel(to rawHeight: CGFloat) {
        let clamped = max(96, min(640, ceil(rawHeight)))
        guard abs(clamped - currentHeight) > 1 else { return }
        currentHeight = clamped
        var frame = panel.frame
        let topY = frame.maxY
        frame.size.height = clamped
        frame.origin.y = topY - clamped
        panel.setFrame(frame, display: true, animate: false)
    }

    @MainActor private func showPanel(reposition: Bool) {
        if reposition || !hasPositionedOnce {
            let mouse = NSEvent.mouseLocation
            let screen = NSScreen.screens.first(where: { NSMouseInRect(mouse, $0.frame, false) }) ?? NSScreen.main ?? NSScreen.screens.first
            if let vf = screen?.visibleFrame {
                let w: CGFloat = 580
                let x = vf.midX - w / 2
                let topY = vf.maxY - 68
                panel.setFrame(NSRect(x: x, y: topY - currentHeight, width: w, height: currentHeight), display: true)
                hasPositionedOnce = true
            }
        }
        panel.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @MainActor private func hidePanel() {
        panel.orderOut(nil)
    }

    private func setupMenuBar() {
        let mainMenu = NSMenu()
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Vision Harness beenden", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu

        let editMenuItem = NSMenuItem()
        mainMenu.addItem(editMenuItem)
        let editMenu = NSMenu(title: "Bearbeiten")
        editMenu.addItem(withTitle: "Ausschneiden", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Kopieren", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Einsetzen", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Alles auswählen", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        NSApp.mainMenu = mainMenu

        contextMenu = NSMenu()
        contextMenu.addItem(withTitle: "Overlay ein-/ausblenden", action: #selector(toggleOverlay), keyEquivalent: "")
        contextMenu.addItem(withTitle: "Dialog Arena starten/stoppen", action: #selector(toggleArena), keyEquivalent: "")
        contextMenu.addItem(withTitle: "Lauf stoppen", action: #selector(stopAgent), keyEquivalent: "")
        contextMenu.addItem(withTitle: "Logs öffnen", action: #selector(openLogs), keyEquivalent: "")
        contextMenu.addItem(.separator())
        contextMenu.addItem(withTitle: "Vision Harness beenden", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let btn = statusItem.button {
            btn.image = NSImage(systemSymbolName: "eye.circle", accessibilityDescription: "Vision Harness")
            btn.target = self
            btn.action = #selector(statusItemClicked(_:))
            btn.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }
    }

    @MainActor @objc private func statusItemClicked(_ sender: NSStatusBarButton) {
        if let event = NSApp.currentEvent, event.type == .rightMouseUp {
            statusItem.menu = contextMenu
            statusItem.button?.performClick(nil)
            statusItem.menu = nil
        } else {
            toggleOverlay()
        }
    }

    @MainActor @objc private func toggleOverlay() {
        if panel.isVisible {
            hidePanel()
        } else {
            showPanel(reposition: false)
        }
    }

    @MainActor @objc private func openLogs() {
        controller.openDebugFolder()
    }

    @MainActor @objc private func stopAgent() {
        controller.stopRun(reason: "Über Menüleiste gestoppt")
    }

    @MainActor @objc private func toggleArena() {
        controller.toggleArena()
    }
}
