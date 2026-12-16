import Foundation

// Shared state types for the VisionHarness menu bar command overlay.

struct ModelOption: Identifiable, Hashable {
    let id: String
    let cached: Bool
    let sizeGB: Double?

    var displayLabel: String {
        let short = id.split(separator: "/").last.map(String.init) ?? id
        if cached, let gb = sizeGB {
            return "\(short)  (\(String(format: "%.1f", gb)) GB · lokal)"
        }
        return "\(short)  (Download)"
    }
}

struct StepItem: Identifiable {
    let id = UUID()
    let step: Int
    let view: String
    let crop: String
    let visionTokens: Int
    let outTokens: Int
    let totalMs: Int
    let encodeMs: Int
    let prefillMs: Int
    let decodeMs: Int
    let actionKind: String
    let actionSummary: String
    let rawOutput: String
    let framePath: String?
    let dryRun: Bool

    var symbolName: String {
        switch actionKind {
        case "open_app": return "app.badge"
        case "click", "double_click", "right_click": return "cursorarrow.click"
        case "type": return "keyboard"
        case "key": return "command"
        case "scroll": return "arrow.up.arrow.down"
        case "done": return "checkmark.circle.fill"
        case "need_full_screen": return "rectangle.dashed"
        default: return "clock"
        }
    }
}

enum RunMode: String, CaseIterable, Identifiable {
    case stream = "stream"
    case react = "react"
    var id: String { rawValue }
    var title: String { self == .stream ? "Delta" : "ReAct" }
}
