import AppKit
import Foundation

// VisionArena: Native macOS desktop insect arena for real-time computer-use A/B benchmarks.
// Spawns visually distinct static dark FLIES and flying yellow-black WASPS directly over
// your real desktop (with an invisible wallpaper click-shield so macOS never hides icons).
// Ground truth is streamed to /tmp/vision-arena/events.jsonl.

func nowNs() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }

struct SplitMix64 {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform(_ low: Double, _ high: Double) -> Double {
        low + (high - low) * Double(next() >> 11) / Double(1 << 53)
    }
    mutating func origin(of size: CGSize, in area: CGRect) -> CGPoint {
        CGPoint(
            x: uniform(area.minX, area.maxX - size.width).rounded(.down),
            y: uniform(area.minY, area.maxY - size.height).rounded(.down)
        )
    }
}

@discardableResult
func schedule(_ seconds: Double, repeats: Bool = false, _ action: @escaping @MainActor () -> Void) -> Timer {
    let timer = Timer(timeInterval: seconds, repeats: repeats) { _ in MainActor.assumeIsolated { action() } }
    RunLoop.main.add(timer, forMode: .common)
    return timer
}

final class ArenaEventLog {
    private let file: UnsafeMutablePointer<FILE>
    init(directory: String = "/tmp/vision-arena", name: String = "events.jsonl") {
        try? FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        let path = directory + "/" + name
        guard let f = fopen(path, "w") else { exit(1) }
        file = f
    }
    @discardableResult
    func write(_ event: String, _ extra: [String: Any] = [:]) -> UInt64 {
        let t = nowNs()
        var obj = extra
        obj["t_ns"] = Int64(bitPattern: t)
        obj["event"] = event
        if let data = try? JSONSerialization.data(withJSONObject: obj),
           let line = String(data: data, encoding: .utf8) {
            fputs(line + "\n", file)
            fflush(file)
        }
        return t
    }
}

final class NonActivatingPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

final class WallpaperShieldWindow: NSWindow {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

final class ShieldView: NSView {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with event: NSEvent) {}
}

enum InsectSpecies: String {
    case fly   // dark charcoal static housefly
    case wasp  // vivid yellow-and-black striped flying wasp
}

final class InsectView: NSView {
    let species: InsectSpecies
    var onClick: ((NSEvent) -> Void)?
    var wingPhase: CGFloat = 0
    var headingAngle: CGFloat = 0
    var isSwatted = false
    var splatLabel = ""

    init(frame: NSRect, species: InsectSpecies) {
        self.species = species
        super.init(frame: frame)
    }
    required init?(coder: NSCoder) { fatalError("unused") }

    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with event: NSEvent) { onClick?(event) }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.clear(bounds)
        let cx = bounds.midX
        let cy = bounds.midY

        if isSwatted {
            ctx.saveGState()
            ctx.translateBy(x: cx, y: cy)
            let rays = 10
            let path = CGMutablePath()
            for i in 0 ..< rays * 2 {
                let angle = CGFloat(i) * .pi / CGFloat(rays)
                let r: CGFloat = (i % 2 == 0) ? 46 : 23
                let pt = CGPoint(x: cos(angle) * r, y: sin(angle) * r)
                if i == 0 { path.move(to: pt) } else { path.addLine(to: pt) }
            }
            path.closeSubpath()
            let fillCol = species == .wasp
                ? NSColor(srgbRed: 0.14, green: 0.78, blue: 0.36, alpha: 0.95)
                : NSColor(srgbRed: 0.22, green: 0.60, blue: 0.94, alpha: 0.95)
            ctx.addPath(path)
            ctx.setFillColor(fillCol.cgColor)
            ctx.fillPath()
            ctx.addPath(path)
            ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.92).cgColor)
            ctx.setLineWidth(2.5)
            ctx.strokePath()
            ctx.restoreGState()

            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 13, weight: .heavy),
                .foregroundColor: NSColor.white,
            ]
            let text = splatLabel.isEmpty ? "SPLAT!" : splatLabel
            let sz = (text as NSString).size(withAttributes: attrs)
            (text as NSString).draw(at: CGPoint(x: cx - sz.width / 2, y: cy - sz.height / 2), withAttributes: attrs)
            return
        }

        ctx.saveGState()
        // Solid invisible hit-test backing across full 128x128 swatter target
        ctx.setFillColor(NSColor(white: 0.5, alpha: 0.012).cgColor)
        ctx.fill(bounds)
        ctx.translateBy(x: cx, y: cy)
        ctx.rotate(by: headingAngle)

        if species == .wasp {
            drawWasp(ctx)
        } else {
            drawFly(ctx)
        }
        ctx.restoreGState()
    }

    private func drawWasp(_ ctx: CGContext) {
        // Subtle warm bright halo so the yellow-black wasp pops against both dark grass & clouds
        ctx.setFillColor(NSColor(srgbRed: 1.0, green: 0.94, blue: 0.55, alpha: 0.36).cgColor)
        ctx.fillEllipse(in: CGRect(x: -48, y: -48, width: 96, height: 96))
        ctx.setStrokeColor(NSColor(srgbRed: 0.95, green: 0.72, blue: 0.0, alpha: 0.55).cgColor)
        ctx.setLineWidth(1.6)
        ctx.strokeEllipse(in: CGRect(x: -48, y: -48, width: 96, height: 96))

        // Six yellow-tipped legs
        ctx.setStrokeColor(NSColor(srgbRed: 0.16, green: 0.12, blue: 0.04, alpha: 0.95).cgColor)
        ctx.setLineWidth(2.4)
        ctx.setLineCap(.round)
        for side: CGFloat in [-1, 1] {
            for (yOff, reach, bend) in [(-14.0, 26.0, -24.0), (-2.0, 31.0, 4.0), (10.0, 30.0, 28.0)] {
                ctx.move(to: CGPoint(x: side * 7, y: yOff))
                ctx.addLine(to: CGPoint(x: side * (reach * 0.65), y: yOff + (bend - yOff) * 0.45))
                ctx.addLine(to: CGPoint(x: side * reach, y: bend))
                ctx.strokePath()
            }
        }

        // Sharp golden-tinted wasp wings (fluttering fast)
        let flutter = sin(wingPhase) * 0.25
        for side: CGFloat in [-1, 1] {
            ctx.saveGState()
            ctx.translateBy(x: side * 6, y: -7)
            ctx.rotate(by: side * (0.42 + flutter))
            let wingRect = CGRect(x: side > 0 ? -4 : -40, y: -12, width: 44, height: 18)
            ctx.setFillColor(NSColor(srgbRed: 1.0, green: 0.96, blue: 0.76, alpha: 0.85).cgColor)
            ctx.fillEllipse(in: wingRect)
            ctx.setStrokeColor(NSColor(srgbRed: 0.62, green: 0.46, blue: 0.08, alpha: 0.9).cgColor)
            ctx.setLineWidth(1.6)
            ctx.strokeEllipse(in: wingRect)
            ctx.restoreGState()
        }

        // Pointed vivid YELLOW & BLACK striped wasp abdomen
        let abdRect = CGRect(x: -14, y: 2, width: 28, height: 38)
        ctx.saveGState()
        let abdPath = CGPath(ellipseIn: abdRect, transform: nil)
        ctx.addPath(abdPath)
        ctx.clip()
        // Bright yellow base
        ctx.setFillColor(NSColor(srgbRed: 1.0, green: 0.82, blue: 0.0, alpha: 1.0).cgColor)
        ctx.fill(abdRect)
        // Bold jet-black stripes
        ctx.setFillColor(NSColor(srgbRed: 0.06, green: 0.06, blue: 0.07, alpha: 1.0).cgColor)
        for stripeY: CGFloat in [4, 15, 26, 35] {
            ctx.fill(CGRect(x: -16, y: stripeY, width: 32, height: 5.5))
        }
        ctx.restoreGState()
        ctx.setStrokeColor(NSColor(srgbRed: 0.08, green: 0.07, blue: 0.05, alpha: 1.0).cgColor)
        ctx.setLineWidth(1.8)
        ctx.strokeEllipse(in: abdRect)

        // Tiny stinger
        ctx.setStrokeColor(NSColor(srgbRed: 0.08, green: 0.07, blue: 0.05, alpha: 1.0).cgColor)
        ctx.setLineWidth(2.4)
        ctx.move(to: CGPoint(x: 0, y: 39))
        ctx.addLine(to: CGPoint(x: 0, y: 46))
        ctx.strokePath()

        // Thorax (black with yellow shoulder markings)
        ctx.setFillColor(NSColor(srgbRed: 0.08, green: 0.08, blue: 0.09, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: -11, y: -16, width: 22, height: 21))
        ctx.setFillColor(NSColor(srgbRed: 1.0, green: 0.82, blue: 0.0, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: -8, y: -12, width: 5, height: 9))
        ctx.fillEllipse(in: CGRect(x: 3, y: -12, width: 5, height: 9))

        // Yellow-faced head + dark eyes + antennae
        ctx.setFillColor(NSColor(srgbRed: 1.0, green: 0.80, blue: 0.0, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: -10, y: -29, width: 20, height: 15))
        ctx.setFillColor(NSColor(srgbRed: 0.06, green: 0.06, blue: 0.08, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: -10, y: -28, width: 6, height: 10))
        ctx.fillEllipse(in: CGRect(x: 4, y: -28, width: 6, height: 10))
        ctx.setStrokeColor(NSColor(srgbRed: 0.10, green: 0.08, blue: 0.04, alpha: 1.0).cgColor)
        ctx.setLineWidth(1.8)
        ctx.move(to: CGPoint(x: -4, y: -28))
        ctx.addLine(to: CGPoint(x: -12, y: -39))
        ctx.move(to: CGPoint(x: 4, y: -28))
        ctx.addLine(to: CGPoint(x: 12, y: -39))
        ctx.strokePath()
    }

    private func drawFly(_ ctx: CGContext) {
        // Cool light halo for contrast over dark wallpaper
        ctx.setFillColor(NSColor(white: 1.0, alpha: 0.30).cgColor)
        ctx.fillEllipse(in: CGRect(x: -44, y: -44, width: 88, height: 88))
        ctx.setStrokeColor(NSColor(white: 0.0, alpha: 0.16).cgColor)
        ctx.setLineWidth(1.2)
        ctx.strokeEllipse(in: CGRect(x: -44, y: -44, width: 88, height: 88))

        // Six dark legs
        ctx.setStrokeColor(NSColor(srgbRed: 0.10, green: 0.10, blue: 0.12, alpha: 0.95).cgColor)
        ctx.setLineWidth(2.4)
        ctx.setLineCap(.round)
        for side: CGFloat in [-1, 1] {
            for (yOff, reach, bend) in [(-14.0, 26.0, -22.0), (0.0, 30.0, 2.0), (14.0, 28.0, 24.0)] {
                ctx.move(to: CGPoint(x: side * 8, y: yOff))
                ctx.addLine(to: CGPoint(x: side * (reach * 0.65), y: yOff + (bend - yOff) * 0.45))
                ctx.addLine(to: CGPoint(x: side * reach, y: bend))
                ctx.strokePath()
            }
        }

        // Cool pale blue-grey housefly wings
        let flutter = sin(wingPhase) * 0.14
        for side: CGFloat in [-1, 1] {
            ctx.saveGState()
            ctx.translateBy(x: side * 6, y: -4)
            ctx.rotate(by: side * (0.48 + flutter))
            let wingRect = CGRect(x: side > 0 ? -4 : -34, y: -14, width: 38, height: 22)
            ctx.setFillColor(NSColor(srgbRed: 0.84, green: 0.92, blue: 0.98, alpha: 0.80).cgColor)
            ctx.fillEllipse(in: wingRect)
            ctx.setStrokeColor(NSColor(srgbRed: 0.25, green: 0.34, blue: 0.44, alpha: 0.82).cgColor)
            ctx.setLineWidth(1.5)
            ctx.strokeEllipse(in: wingRect)
            ctx.restoreGState()
        }

        // Solid dark slate-grey round housefly abdomen (NO yellow)
        let abdomen = CGRect(x: -15, y: 2, width: 30, height: 32)
        ctx.setFillColor(NSColor(srgbRed: 0.14, green: 0.16, blue: 0.20, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: abdomen)
        ctx.setStrokeColor(NSColor(srgbRed: 0.34, green: 0.38, blue: 0.46, alpha: 0.85).cgColor)
        ctx.setLineWidth(1.6)
        ctx.strokeEllipse(in: abdomen)

        // Thorax
        ctx.setFillColor(NSColor(srgbRed: 0.10, green: 0.11, blue: 0.14, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: -12, y: -14, width: 24, height: 22))

        // Head + dark red compound eyes
        ctx.setFillColor(NSColor(srgbRed: 0.10, green: 0.10, blue: 0.12, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: -10, y: -27, width: 20, height: 16))
        ctx.setFillColor(NSColor(srgbRed: 0.72, green: 0.14, blue: 0.16, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: -11, y: -28, width: 10, height: 11))
        ctx.fillEllipse(in: CGRect(x: 1, y: -28, width: 10, height: 11))
    }
}

private struct InsectSpec {
    let species: InsectSpecies
    let spawnAt: Double
    let speed: Double
    let angle: Double
}

private final class ActiveInsect {
    let id: Int
    let spec: InsectSpec
    let panel: NonActivatingPanel
    let view: InsectView
    let shownNs: UInt64
    var pos: CGPoint
    var vx: Double
    var vy: Double
    var swatted = false

    init(id: Int, spec: InsectSpec, panel: NonActivatingPanel, view: InsectView, shownNs: UInt64, pos: CGPoint) {
        self.id = id
        self.spec = spec
        self.panel = panel
        self.view = view
        self.shownNs = shownNs
        self.pos = pos
        self.vx = cos(spec.angle) * spec.speed
        self.vy = sin(spec.angle) * spec.speed
    }
}

@MainActor final class ArenaController {
    private static let insectSize = CGSize(width: 128, height: 128)
    private static let maxSimultaneous = 6

    private let log = ArenaEventLog()
    private let durationSeconds: Double
    private let specs: [InsectSpec]
    private let startOrigins: [CGPoint]
    private let boundsArea: CGRect
    private let avoidRect: CGRect
    private let shield: WallpaperShieldWindow
    private var active: [Int: ActiveInsect] = [:]
    private var spawnedCount = 0
    private var waspsSwatted = 0
    private var fliesSwatted = 0
    private var latencies: [Double] = []
    private var timers: [Timer] = []
    private var animTimer: Timer?
    private var lastTickNs: UInt64 = 0
    private var ended = false

    init(durationSeconds: Double, seedValue: UInt64, avoidRect: CGRect, paceScale: Double) {
        self.durationSeconds = max(5.0, durationSeconds)
        self.avoidRect = avoidRect.insetBy(dx: -76, dy: -76)

        let screen = NSScreen.screens[0].frame.size
        self.boundsArea = CGRect(
            x: 80,
            y: 96,
            width: screen.width - 160,
            height: max(300, screen.height - 290)
        )

        let shieldWin = WallpaperShieldWindow(
            contentRect: NSScreen.screens[0].frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        shieldWin.level = NSWindow.Level(rawValue: NSWindow.Level.normal.rawValue - 1)
        shieldWin.isOpaque = false
        shieldWin.backgroundColor = NSColor(white: 0.0, alpha: 0.002)
        shieldWin.hasShadow = false
        shieldWin.collectionBehavior = [.canJoinAllSpaces, .stationary]
        shieldWin.contentView = ShieldView(frame: NSScreen.screens[0].frame)
        self.shield = shieldWin

        // Repeating deterministic 16-second wave cycle where BOTH dark FLIES and yellow WASPS
        // fly at identical speeds (22–26 px/s) — including simultaneous parallel spawns — so
        // motion alone NEVER distinguishes target from distractor: the VLM MUST visually classify
        // species inside each 32x32 delta crop.
        let cyclePeriod = 16.0 * paceScale
        let pattern: [(species: InsectSpecies, offset: Double, speed: Double, angle: Double)] = [
            (.wasp, 0.8, 22, 0.25),      // flying yellow wasp
            (.fly,  2.8, 22, -0.35),     // flying dark fly (same speed!)
            (.wasp, 4.8, 24, 2.75),      // PARALLEL: flying wasp + flying fly at the exact same instant!
            (.fly,  4.8, 24, 0.30),
            (.wasp, 7.8, 26, -0.30),     // solo flying wasp
            (.wasp, 10.4, 22, 0.40),     // PARALLEL DOUBLE WASPS!
            (.wasp, 10.4, 24, 2.55),
            (.fly,  13.2, 24, -0.20),    // flying dark fly (same speed!)
        ]

        var generated: [InsectSpec] = []
        var cycle = 0
        while true {
            let baseT = Double(cycle) * cyclePeriod
            if baseT >= self.durationSeconds - 1.2 { break }
            for item in pattern {
                let spawnT = baseT + item.offset * paceScale
                if spawnT >= self.durationSeconds - 1.0 { break }
                let angleShift = Double(cycle % 4) * 0.72
                generated.append(
                    InsectSpec(species: item.species, spawnAt: spawnT, speed: item.speed, angle: item.angle + angleShift)
                )
            }
            cycle += 1
        }
        self.specs = generated

        var rng = SplitMix64(seed: seedValue)
        var placed: [CGRect] = []
        var pts: [CGPoint] = []
        for idx in 0 ..< generated.count {
            var candidate = rng.origin(of: Self.insectSize, in: boundsArea)
            for attempt in 0 ..< 250 {
                let rect = CGRect(origin: candidate, size: Self.insectSize)
                if rect.intersects(self.avoidRect) {
                    candidate = rng.origin(of: Self.insectSize, in: boundsArea)
                    continue
                }
                let padded = rect.insetBy(dx: -180, dy: -180)
                let recentStart = max(0, idx - 3)
                let tooClose = placed[recentStart...].contains { $0.intersects(padded) }
                if !tooClose || attempt > 210 { break }
                candidate = rng.origin(of: Self.insectSize, in: boundsArea)
            }
            placed.append(CGRect(origin: candidate, size: Self.insectSize))
            pts.append(candidate)
        }
        self.startOrigins = pts
    }

    func start() {
        let screen = NSScreen.screens[0].frame.size
        shield.orderBack(nil)
        log.write("session_start", [
            "mode": "vision_arena",
            "duration_s": durationSeconds,
            "scheduled": specs.count,
            "screen": ["w": Int(screen.width), "h": Int(screen.height)],
        ])

        lastTickNs = nowNs()
        animTimer = schedule(1.0 / 30.0, repeats: true) { self.tickAnimation() }

        for idx in 0 ..< specs.count {
            let id = idx + 1
            let spec = specs[idx]
            timers.append(schedule(spec.spawnAt) {
                self.spawnInsect(id: id, spec: spec, origin: self.startOrigins[idx])
            })
        }
        timers.append(schedule(durationSeconds) { self.finish() })
    }

    private func spawnInsect(id: Int, spec: InsectSpec, origin: CGPoint) {
        guard !ended else { return }
        let liveCount = active.values.filter { !$0.swatted }.count
        guard liveCount < Self.maxSimultaneous else { return }

        let size = Self.insectSize
        let screenH = NSScreen.screens[0].frame.height
        let cocoaOrigin = CGPoint(x: origin.x, y: screenH - origin.y - size.height)

        let panel = NonActivatingPanel(
            contentRect: CGRect(origin: cocoaOrigin, size: size),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = .floating
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let view = InsectView(frame: CGRect(origin: .zero, size: size), species: spec.species)
        view.headingAngle = spec.speed > 0 ? CGFloat(spec.angle + .pi / 2) : CGFloat(spec.angle)
        panel.contentView = view
        panel.orderFrontRegardless()
        panel.displayIfNeeded()
        CATransaction.flush()

        spawnedCount += 1
        let shownNs = log.write("stimulus", [
            "trial": id,
            "species": spec.species.rawValue,
            "kind": spec.speed > 0 ? "flying" : "static",
            "speed": spec.speed,
            "popup": ["x": origin.x, "y": origin.y, "w": size.width, "h": size.height],
        ])

        let item = ActiveInsect(id: id, spec: spec, panel: panel, view: view, shownNs: shownNs, pos: origin)
        view.onClick = { [weak self] event in
            MainActor.assumeIsolated { self?.handleClick(id: id, event: event) }
        }
        active[id] = item
    }

    private func tickAnimation() {
        let now = nowNs()
        let dt = min(0.1, Double(now - lastTickNs) / 1e9)
        lastTickNs = now
        let screenH = NSScreen.screens[0].frame.height
        let maxX = boundsArea.maxX - Self.insectSize.width
        let maxY = boundsArea.maxY - Self.insectSize.height

        for item in active.values where !item.swatted {
            item.view.wingPhase += CGFloat(dt * (item.spec.speed > 0 ? 52.0 : 18.0))
            if item.spec.speed > 0 {
                var nx = item.pos.x + item.vx * dt
                var ny = item.pos.y + item.vy * dt
                if nx < boundsArea.minX { nx = boundsArea.minX; item.vx = abs(item.vx) }
                if nx > maxX { nx = maxX; item.vx = -abs(item.vx) }
                if ny < boundsArea.minY { ny = boundsArea.minY; item.vy = abs(item.vy) }
                if ny > maxY { ny = maxY; item.vy = -abs(item.vy) }

                let nextRect = CGRect(origin: CGPoint(x: nx, y: ny), size: Self.insectSize)
                if nextRect.intersects(avoidRect) {
                    if item.pos.x + Self.insectSize.width <= avoidRect.minX + 12 {
                        item.vx = -abs(item.vx)
                        nx = min(nx, avoidRect.minX - Self.insectSize.width - 2)
                    } else if item.pos.y + Self.insectSize.height <= avoidRect.minY + 12 {
                        item.vy = -abs(item.vy)
                        ny = min(ny, avoidRect.minY - Self.insectSize.height - 2)
                    } else {
                        item.vx = -item.vx
                        item.vy = -item.vy
                    }
                }
                item.pos = CGPoint(x: nx, y: ny)
                item.view.headingAngle = CGFloat(atan2(item.vy, item.vx) + .pi / 2)
                item.panel.setFrameOrigin(CGPoint(x: nx, y: screenH - ny - Self.insectSize.height))
            }
            item.view.needsDisplay = true
        }
    }

    private func handleClick(id: Int, event: NSEvent) {
        guard let item = active[id], !item.swatted else { return }
        item.swatted = true
        let local = item.view.convert(event.locationInWindow, from: nil)
        let t = log.write("click", [
            "trial": id,
            "species": item.spec.species.rawValue,
            "kind": item.spec.speed > 0 ? "flying" : "static",
            "x": item.pos.x + local.x,
            "y": item.pos.y + local.y,
            "hit": true,
        ])
        let latencyMs = (Double(t - item.shownNs) / 1000.0).rounded() / 1000.0
        latencies.append(latencyMs)
        if item.spec.species == .wasp { waspsSwatted += 1 } else { fliesSwatted += 1 }

        log.write("trial_end", [
            "trial": id,
            "species": item.spec.species.rawValue,
            "task": item.spec.speed > 0 ? "flying" : "static",
            "success": true,
            "latency_ms": latencyMs,
        ])

        let tag = item.spec.species == .wasp ? "WASP!" : "FLY!"
        item.view.isSwatted = true
        item.view.splatLabel = String(format: "%@ %.1fs", tag, latencyMs / 1000.0)
        item.view.needsDisplay = true
        schedule(0.32) {
            item.panel.orderOut(nil)
            self.active.removeValue(forKey: id)
        }
    }

    func finish() {
        guard !ended else { return }
        ended = true
        timers.forEach { $0.invalidate() }
        timers = []
        animTimer?.invalidate()
        animTimer = nil
        for item in active.values { item.panel.orderOut(nil) }
        active.removeAll()
        shield.orderOut(nil)

        let sorted = latencies.sorted()
        let median: Double? = sorted.isEmpty ? nil : (
            sorted.count % 2 == 1 ? sorted[sorted.count / 2] : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2.0
        )
        var summary: [String: Any] = [
            "wasps_swatted": waspsSwatted,
            "flies_swatted": fliesSwatted,
            "total_swatted": waspsSwatted + fliesSwatted,
            "spawned": spawnedCount,
            "duration_s": durationSeconds,
        ]
        if let median { summary["median_latency_ms"] = median }
        log.write("session_end", ["summary": summary])
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
            NSApp.terminate(nil)
        }
    }
}

@main
final class VisionArenaApp: NSObject, NSApplicationDelegate {
    private var insectController: ArenaController?
    private var dialogController: DialogArenaController?

    private static func argValue(_ flag: String) -> String? {
        guard let idx = CommandLine.arguments.firstIndex(of: flag), idx + 1 < CommandLine.arguments.count else {
            return nil
        }
        return CommandLine.arguments[idx + 1]
    }

    static func main() {
        let app = NSApplication.shared
        let delegate = VisionArenaApp()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let screen = NSScreen.screens[0].frame.size
        let duration = Self.argValue("--duration").flatMap(Double.init) ?? 60.0
        let seedVal = Self.argValue("--seed").flatMap(UInt64.init) ?? 20_261_215
        let pace = Self.argValue("--pace").flatMap(Double.init) ?? 1.0
        let theme = (Self.argValue("--theme") ?? "dialogs").lowercased()
        var avoidRect = CGRect(x: screen.width - 1100, y: screen.height - 700, width: 1100, height: 700)
        if let r = Self.argValue("--avoid-rect") {
            let parts = r.split(separator: ",").compactMap { Double($0) }
            if parts.count == 4 { avoidRect = CGRect(x: parts[0], y: parts[1], width: parts[2], height: parts[3]) }
        }
        if theme == "insects" {
            let ctrl = ArenaController(durationSeconds: duration, seedValue: seedVal, avoidRect: avoidRect, paceScale: pace)
            self.insectController = ctrl
            ctrl.start()
        } else {
            let ctrl = DialogArenaController(durationSeconds: duration, seedValue: seedVal, avoidRect: avoidRect, paceScale: pace)
            self.dialogController = ctrl
            ctrl.start()
        }
    }
}
