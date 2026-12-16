import AppKit
import CoreGraphics
import Foundation

// Click-through desktop overlay:
// - Glowing blue perimeter screen frame while the agent is actively working
// - Compact floating status pill docked cleanly at bottom-center
// - Smooth cursor halo & expanding click ripple on mouse actions

@MainActor final class DesktopOverlay {
    private let panel: NSPanel
    private let store: VisionFrameStore
    private let borderLayer = CALayer()
    private let haloLayer = CALayer()
    private let dotLayer = CALayer()
    private let pillBg = CALayer()
    private let pillDot = CALayer()
    private let pillText = CATextLayer()
    private var isWorking = false

    init(screen: NSScreen, store: VisionFrameStore) {
        self.store = store
        panel = NSPanel(
            contentRect: screen.frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = .statusBar
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.contentView!.wantsLayer = true
        panel.setFrame(screen.frame, display: false)

        let root = panel.contentView!.layer!

        // Clean static perimeter border (zero shadow blur / 60fps compositing GPU overhead)
        borderLayer.frame = root.bounds.insetBy(dx: 2, dy: 2)
        borderLayer.cornerRadius = 10
        borderLayer.borderWidth = 3.5
        borderLayer.borderColor = NSColor.systemBlue.withAlphaComponent(0.85).cgColor
        borderLayer.opacity = 0
        root.addSublayer(borderLayer)

        // Smooth pointer halo
        haloLayer.bounds = CGRect(x: 0, y: 0, width: 44, height: 44)
        haloLayer.cornerRadius = 22
        haloLayer.borderWidth = 2.5
        haloLayer.borderColor = NSColor.systemBlue.withAlphaComponent(0.95).cgColor
        haloLayer.backgroundColor = NSColor.systemBlue.withAlphaComponent(0.15).cgColor
        haloLayer.shadowColor = NSColor.systemBlue.cgColor
        haloLayer.shadowOpacity = 0.5
        haloLayer.shadowRadius = 10
        haloLayer.shadowOffset = .zero
        haloLayer.opacity = 0
        root.addSublayer(haloLayer)

        // Crisp center pointer dot
        dotLayer.bounds = CGRect(x: 0, y: 0, width: 10, height: 10)
        dotLayer.cornerRadius = 5
        dotLayer.backgroundColor = NSColor.systemBlue.cgColor
        dotLayer.borderWidth = 1.5
        dotLayer.borderColor = NSColor.white.cgColor
        dotLayer.opacity = 0
        root.addSublayer(dotLayer)

        // Compact floating working pill docked cleanly at bottom-center of display
        pillBg.cornerRadius = 16
        pillBg.backgroundColor = NSColor(calibratedRed: 0.08, green: 0.09, blue: 0.13, alpha: 0.88).cgColor
        pillBg.borderWidth = 1.2
        pillBg.borderColor = NSColor.systemBlue.withAlphaComponent(0.65).cgColor
        pillBg.shadowColor = NSColor.black.cgColor
        pillBg.shadowOpacity = 0.35
        pillBg.shadowRadius = 14
        pillBg.shadowOffset = CGSize(width: 0, height: -2)
        pillBg.opacity = 0
        root.addSublayer(pillBg)

        pillDot.bounds = CGRect(x: 0, y: 0, width: 8, height: 8)
        pillDot.cornerRadius = 4
        pillDot.backgroundColor = NSColor.systemBlue.cgColor
        pillBg.addSublayer(pillDot)

        pillText.contentsScale = screen.backingScaleFactor
        pillText.font = NSFont.systemFont(ofSize: 12.5, weight: .medium)
        pillText.fontSize = 12.5
        pillText.foregroundColor = NSColor.white.cgColor
        pillText.alignmentMode = .left
        pillBg.addSublayer(pillText)

        panel.orderFrontRegardless()
    }

    private func flipPoint(_ pt: CGPoint) -> CGPoint {
        CGPoint(x: pt.x, y: panel.frame.height - pt.y)
    }

    func setWorking(_ active: Bool, label: String? = nil) {
        isWorking = active
        if active {
            CATransaction.begin()
            CATransaction.setAnimationDuration(0.20)
            borderLayer.opacity = 1
            CATransaction.commit()

            showBottomPill(label ?? "Vision arbeitet… · 2× Esc zum Stoppen", thinking: true)
        } else {
            clear()
        }
    }

    func clear() {
        isWorking = false
        borderLayer.removeAnimation(forKey: "workingPulse")
        pillDot.removeAnimation(forKey: "dotPulse")
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.22)
        borderLayer.opacity = 0
        haloLayer.opacity = 0
        dotLayer.opacity = 0
        pillBg.opacity = 0
        CATransaction.commit()
    }

    func movePointer(to pt: CGPoint) {
        let p = flipPoint(pt)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        haloLayer.position = p
        dotLayer.position = p
        haloLayer.opacity = 1
        dotLayer.opacity = 1
        CATransaction.commit()
        let until = ProcessInfo.processInfo.systemUptime + visionOwnDamageSeconds
        store.registerOwnDamage(CGRect(x: pt.x - 32, y: pt.y - 32, width: 64, height: 64), until: until)
    }

    func pulseClick(at pt: CGPoint) {
        let p = flipPoint(pt)
        movePointer(to: pt)

        // Tactile halo press-bounce so every click reads clearly at 60fps
        let press = CAKeyframeAnimation(keyPath: "transform.scale")
        press.values = [1.0, 0.78, 1.06, 1.0]
        press.keyTimes = [0.0, 0.28, 0.72, 1.0]
        press.duration = 0.22
        press.timingFunction = CAMediaTimingFunction(name: .easeOut)
        haloLayer.add(press, forKey: "clickPress")

        let ripple = CALayer()
        ripple.bounds = CGRect(x: 0, y: 0, width: 22, height: 22)
        ripple.position = p
        ripple.cornerRadius = 11
        ripple.borderWidth = 3
        ripple.borderColor = NSColor.systemBlue.cgColor
        ripple.backgroundColor = NSColor.systemBlue.withAlphaComponent(0.20).cgColor
        panel.contentView!.layer!.addSublayer(ripple)

        let scale = CABasicAnimation(keyPath: "transform.scale")
        scale.fromValue = 1.0
        scale.toValue = 3.2
        scale.duration = 0.42
        scale.timingFunction = CAMediaTimingFunction(name: .easeOut)

        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = 0.95
        fade.toValue = 0.0
        fade.duration = 0.42
        fade.timingFunction = CAMediaTimingFunction(name: .easeOut)

        let group = CAAnimationGroup()
        group.animations = [scale, fade]
        group.duration = 0.42
        group.isRemovedOnCompletion = false
        group.fillMode = .forwards

        CATransaction.begin()
        CATransaction.setCompletionBlock { ripple.removeFromSuperlayer() }
        ripple.add(group, forKey: "clickRipple")
        CATransaction.commit()

        let until = ProcessInfo.processInfo.systemUptime + 0.55
        store.registerOwnDamage(CGRect(x: pt.x - 45, y: pt.y - 45, width: 90, height: 90), until: until)
    }

    private func showBottomPill(_ text: String, thinking: Bool) {
        let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 12.5, weight: .medium)]
        let textW = ceil((text as NSString).size(withAttributes: attrs).width)
        let pw = max(180, min(560, textW + 42))
        let ph: CGFloat = 32
        let centerX = panel.frame.width / 2
        // Docked cleanly at bottom-center (54 pt above the bottom screen edge, in AppKit bottom-left coordinates)
        let centerY: CGFloat = 54

        CATransaction.begin()
        CATransaction.setAnimationDuration(0.16)
        pillBg.bounds = CGRect(x: 0, y: 0, width: pw, height: ph)
        pillBg.position = CGPoint(x: centerX, y: centerY)
        pillBg.borderColor = (thinking ? NSColor.systemBlue : NSColor.systemGreen).withAlphaComponent(0.75).cgColor
        pillDot.position = CGPoint(x: 16, y: ph / 2)
        pillDot.backgroundColor = (thinking ? NSColor.systemBlue : NSColor.systemGreen).cgColor
        pillText.frame = CGRect(x: 28, y: 7, width: pw - 38, height: 18)
        pillText.string = text
        pillBg.opacity = 1
        CATransaction.commit()

        let until = ProcessInfo.processInfo.systemUptime + visionOwnDamageSeconds
        let topY = panel.frame.height - centerY
        store.registerOwnDamage(CGRect(x: centerX - pw / 2 - 10, y: topY - ph / 2 - 10, width: pw + 20, height: ph + 20), until: until)
    }

    func update(label: String?, rect: CGRect?, point: CGPoint?, accentRed: Bool) {
        _ = rect
        let until = ProcessInfo.processInfo.systemUptime + visionOwnDamageSeconds

        if let pt = point {
            let p = flipPoint(pt)
            let alreadyThere = hypot(haloLayer.position.x - p.x, haloLayer.position.y - p.y) < 4.0
            CATransaction.begin()
            if alreadyThere {
                CATransaction.setDisableActions(true)
            } else {
                CATransaction.setAnimationDuration(0.14)
                CATransaction.setAnimationTimingFunction(CAMediaTimingFunction(name: .easeOut))
            }
            haloLayer.position = p
            dotLayer.position = p
            haloLayer.opacity = 1
            dotLayer.opacity = 1
            CATransaction.commit()
            store.registerOwnDamage(CGRect(x: pt.x - 36, y: pt.y - 36, width: 72, height: 72), until: until)
        } else if accentRed && haloLayer.opacity > 0.1 {
            // Keep pointer softly visible while model is inferring next step
            CATransaction.begin()
            CATransaction.setAnimationDuration(0.18)
            haloLayer.opacity = 0.45
            dotLayer.opacity = 0.55
            CATransaction.commit()
        }

        if let label, !label.isEmpty {
            if !isWorking { setWorking(true, label: label) }
            else { showBottomPill(label, thinking: accentRed) }
        } else {
            clear()
        }
    }
}
