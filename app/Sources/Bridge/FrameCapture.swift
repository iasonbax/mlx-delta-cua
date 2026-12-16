import AppKit
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

// ScreenCaptureKit stream receiver, dirty-rect store, and embedded BridgeService lifecycle.

let visionSocketPath = "/tmp/vision-bridge.sock"
let visionCaptureFPS: Int32 = 20
let visionClusterGap: CGFloat = 24
let visionOwnDamageSeconds: Double = 0.25

func clusterDirtyRects(_ rects: [CGRect], gap: CGFloat = visionClusterGap) -> [CGRect] {
    var boxes: [CGRect] = []
    for rect in rects where !rect.isEmpty {
        var box = rect
        while let i = boxes.firstIndex(where: { $0.insetBy(dx: -gap, dy: -gap).intersects(box) }) {
            box = box.union(boxes.remove(at: i))
        }
        boxes.append(box)
    }
    return boxes
}

final class VisionFrameStore: @unchecked Sendable {
    private let lock = NSLock()
    private let cond = NSCondition()
    private var latestRGB = Data()
    private var frameWidth = 0
    private var frameHeight = 0
    private var dirtyBoxes: [CGRect] = []
    private var dirtySeq: UInt64 = 0
    private var frameSeq: UInt64 = 0
    private var minFreshSeq: UInt64 = 0
    private var ownAreas: [(rect: CGRect, until: Double)] = []

    func registerOwnDamage(_ rect: CGRect, until: Double) {
        lock.lock()
        ownAreas.append((rect.insetBy(dx: -4, dy: -4), until))
        lock.unlock()
    }

    private func isOwnLocked(_ rect: CGRect, now: Double) -> Bool {
        ownAreas.removeAll { $0.until < now }
        let touched = ownAreas.map(\.rect).filter { $0.intersects(rect) }
        guard let first = touched.first else { return false }
        return touched.dropFirst().reduce(first) { $0.union($1) }.contains(rect)
    }

    func update(rgb: Data, width: Int, height: Int, rawDirty: [CGRect]) {
        let now = ProcessInfo.processInfo.systemUptime
        cond.lock()
        latestRGB = rgb
        frameWidth = width
        frameHeight = height
        frameSeq &+= 1

        lock.lock()
        let filtered = rawDirty.filter { !$0.isEmpty && !isOwnLocked($0, now: now) }
        lock.unlock()

        if !filtered.isEmpty {
            dirtyBoxes.append(contentsOf: filtered)
            dirtySeq &+= 1
        }
        cond.broadcast()
        cond.unlock()
    }

    func resetDirty() {
        cond.lock()
        dirtyBoxes.removeAll()
        cond.unlock()
    }

    /// Marks that an OS input event just completed so the next `grab` waits for a
    /// freshly painted ScreenCaptureKit frame delivered strictly AFTER the input.
    func markPostAction() {
        cond.lock()
        dirtyBoxes.removeAll()
        minFreshSeq = frameSeq &+ 1
        cond.unlock()
    }

    struct Snapshot {
        let rgb: Data
        let width: Int
        let height: Int
        let dirtyUnion: CGRect?
    }

    func grab(waitDirtyMs: Int) -> Snapshot {
        cond.lock()
        defer { cond.unlock() }

        let bootDeadline = Date().addingTimeInterval(2.0)
        while latestRGB.isEmpty && Date() < bootDeadline {
            cond.wait(until: bootDeadline)
        }

        // Never return a pre-action frame captured before mouseUp/keyUp finished painting.
        if frameSeq < minFreshSeq {
            let freshDeadline = Date().addingTimeInterval(max(0.14, Double(waitDirtyMs) / 1000.0))
            while frameSeq < minFreshSeq && Date() < freshDeadline {
                cond.wait(until: freshDeadline)
            }
        }

        if waitDirtyMs > 0 && dirtyBoxes.isEmpty {
            let deadline = Date().addingTimeInterval(Double(waitDirtyMs) / 1000.0)
            let startDirty = dirtySeq
            while dirtyBoxes.isEmpty && dirtySeq == startDirty && Date() < deadline {
                cond.wait(until: deadline)
            }
        }

        let clustered = clusterDirtyRects(dirtyBoxes)
        let unionRect: CGRect? = clustered.first.map { first in
            clustered.dropFirst().reduce(first) { $0.union($1) }
        }
        dirtyBoxes.removeAll()
        return Snapshot(rgb: latestRGB, width: frameWidth, height: frameHeight, dirtyUnion: unionRect)
    }
}

final class CaptureDelegate: NSObject, SCStreamOutput, SCStreamDelegate {
    private let store: VisionFrameStore
    var onError: ((String) -> Void)?

    init(store: VisionFrameStore) { self.store = store }

    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer, of type: SCStreamOutputType) {
        guard let info = (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false)
                            as? [[SCStreamFrameInfo: Any]])?.first,
              info[.status] as? Int == SCFrameStatus.complete.rawValue,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sample) else { return }

        let rawDirty: [CGRect] = (info[.dirtyRects] as? [NSDictionary])?
            .compactMap { CGRect(dictionaryRepresentation: $0 as CFDictionary) } ?? []

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }

        var rgb = Data(count: width * height * 3)
        rgb.withUnsafeMutableBytes { dstBuf in
            let dst = dstBuf.bindMemory(to: UInt8.self).baseAddress!
            let src = base.assumingMemoryBound(to: UInt8.self)
            for y in 0..<height {
                let sRow = src + y * bytesPerRow
                let dRow = dst + y * width * 3
                var sx = 0
                var dx = 0
                for _ in 0..<width {
                    dRow[dx]     = sRow[sx + 2]
                    dRow[dx + 1] = sRow[sx + 1]
                    dRow[dx + 2] = sRow[sx]
                    sx += 4
                    dx += 3
                }
            }
        }
        store.update(rgb: rgb, width: width, height: height, rawDirty: rawDirty)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        onError?(error.localizedDescription)
    }
}

@MainActor final class BridgeService {
    let store = VisionFrameStore()
    var failsafe: VisionFailsafe?
    var overlay: DesktopOverlay?
    private var captureDelegate: CaptureDelegate?
    private var stream: SCStream?
    private var escGlobalMonitor: Any?
    private var escLocalMonitor: Any?
    private var failsafeTimer: DispatchSourceTimer?
    private(set) var screenW = 0
    private(set) var screenH = 0
    private(set) var isCapturing = false

    func start(onAbort: @escaping @Sendable () -> Void, onStatus: @escaping @Sendable (Bool, String?) -> Void) async {
        guard let screen = NSScreen.screens.first else {
            onStatus(false, "Kein Bildschirm gefunden.")
            return
        }
        screenW = Int(screen.frame.width)
        screenH = Int(screen.frame.height)
        let scale = Double(screen.backingScaleFactor)

        let fs = VisionFailsafe(screenHeight: screen.frame.height)
        fs.onAbort = onAbort
        failsafe = fs
        overlay = DesktopOverlay(screen: screen, store: store)

        // Triple-redundant hardware Escape + (0,0) corner monitoring:
        // 1. 30 Hz CGEventSource.keyState hardware poll (works in every macOS app without Input Monitoring!)
        // 2. Local + global NSEvent monitors as immediate fallback
        let poll = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .userInteractive))
        poll.schedule(deadline: .now(), repeating: .milliseconds(33))
        poll.setEventHandler { fs.pollHardwareState() }
        poll.resume()
        failsafeTimer = poll

        escLocalMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            if event.keyCode == 53 { fs.recordEscape() }
            return event
        }
        escGlobalMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { event in
            if event.keyCode == 53 { fs.recordEscape() }
        }

        do {
            let content = try await SCShareableContent.current
            let displayID = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as! CGDirectDisplayID
            guard let display = content.displays.first(where: { $0.displayID == displayID }) else {
                onStatus(false, "Display \(displayID) nicht verfügbar.")
                return
            }
            // Exclude VisionHarness.app (both our overlay and command panel) from capture.
            let me = content.applications.filter { $0.processID == getpid() }
            let config = SCStreamConfiguration()
            config.width = screenW
            config.height = screenH
            config.pixelFormat = kCVPixelFormatType_32BGRA
            config.minimumFrameInterval = CMTime(value: 1, timescale: visionCaptureFPS)
            config.showsCursor = false

            let delegate = CaptureDelegate(store: store)
            delegate.onError = { msg in onStatus(false, msg) }
            let filter = SCContentFilter(display: display, excludingApplications: me, exceptingWindows: [])
            let scStream = SCStream(filter: filter, configuration: config, delegate: delegate)
            try scStream.addStreamOutput(delegate, type: .screen, sampleHandlerQueue: DispatchQueue(label: "vision.harness.capture"))
            try await scStream.startCapture()

            captureDelegate = delegate
            stream = scStream
            isCapturing = true

            startSocketServer(
                store: store,
                failsafe: fs,
                overlay: overlay!,
                screenW: screenW,
                screenH: screenH,
                scale: scale
            )
            onStatus(true, nil)
        } catch {
            isCapturing = false
            onStatus(false, "Bildschirmaufnahme-Recht fehlt: \(error.localizedDescription)")
        }
    }

    func shutdown() {
        failsafeTimer?.cancel()
        failsafeTimer = nil
        if let m = escLocalMonitor { NSEvent.removeMonitor(m) }
        if let m = escGlobalMonitor { NSEvent.removeMonitor(m) }
        unlink(visionSocketPath)
    }
}
