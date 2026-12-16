import AppKit
import ApplicationServices
import SwiftUI

// Spotlight / Gemini-style auto-expanding command overlay and compact step telemetry rows.

private struct ContentHeightKey: PreferenceKey {
    static var defaultValue: CGFloat = 104
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = nextValue()
    }
}

struct GlassBackground: NSViewRepresentable {
    func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        view.material = .popover
        view.blendingMode = .behindWindow
        view.state = .active
        return view
    }

    func updateNSView(_ nsView: NSVisualEffectView, context: Context) {}
}

struct HarnessView: View {
    @ObservedObject var controller: HarnessController
    let onHeightChange: (CGFloat) -> Void
    let onHide: () -> Void
    let onQuit: () -> Void
    @FocusState private var promptFocused: Bool

    private var shortModelName: String {
        controller.activeModelID.split(separator: "/").last.map(String.init) ?? controller.activeModelID
    }

    var body: some View {
        VStack(spacing: 0) {
            // Subtle top drag handle (whole background & edges are also draggable)
            Capsule()
                .fill(.primary.opacity(0.18))
                .frame(width: 36, height: 3.5)
                .padding(.top, 7)
                .padding(.bottom, 2)

            if !controller.screenCaptureOK || (!controller.accessibilityOK && !controller.dryRun) {
                permissionBanner
                Divider().opacity(0.4)
            }

            // Primary Spotlight / Gemini-style auto-growing command bar
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: controller.isRunning ? "waveform.circle.fill" : "eye.circle.fill")
                    .font(.system(size: 20, weight: .regular))
                    .foregroundStyle(controller.isRunning ? Color.accentColor : Color.secondary)

                TextField("Was soll der Mac tun?", text: $controller.goal, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 15, weight: .regular))
                    .lineLimit(1...6)
                    .fixedSize(horizontal: false, vertical: true)
                    .focused($promptFocused)
                    .disabled(controller.isRunning)
                    .onSubmit { controller.runGoal() }

                if controller.isRunning {
                    Button(action: { controller.stopRun() }) {
                        Image(systemName: "stop.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .frame(width: 26, height: 26)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                    .clipShape(Circle())
                    .keyboardShortcut(".", modifiers: .command)
                    .help("Stopp (⌘.)")
                } else {
                    Button(action: { controller.runGoal() }) {
                        Image(systemName: "arrow.up")
                            .font(.system(size: 12, weight: .bold))
                            .frame(width: 26, height: 26)
                    }
                    .buttonStyle(.borderedProminent)
                    .clipShape(Circle())
                    .disabled(controller.goal.trimmingCharacters(in: .whitespaces).isEmpty)
                    .help("Ausführen (Return)")
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 13)

            Divider().opacity(0.35)

            // Compact utility strip (mode toggle, active model pill, options, debug, hide)
            HStack(spacing: 8) {
                Picker("Modus", selection: $controller.mode) {
                    ForEach(RunMode.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
                .frame(width: 116)
                .disabled(controller.isRunning)

                Button(action: { controller.deltaThink.toggle() }) {
                    HStack(spacing: 4) {
                        Image(systemName: "brain")
                            .font(.system(size: 10.5, weight: .semibold))
                        Text("Think")
                            .font(.system(size: 11, weight: .semibold))
                    }
                    .padding(.horizontal, 8.5)
                    .padding(.vertical, 3.5)
                    .background(
                        controller.deltaThink ? Color.accentColor.opacity(0.22) : Color.primary.opacity(0.07),
                        in: Capsule()
                    )
                    .overlay(
                        Capsule().strokeBorder(
                            controller.deltaThink ? Color.accentColor.opacity(0.75) : Color.clear,
                            lineWidth: 1
                        )
                    )
                    .foregroundStyle(controller.deltaThink ? Color.accentColor : Color.secondary)
                }
                .buttonStyle(.plain)
                .disabled(controller.isRunning)
                .help("Kurzes <think>-Reasoning für Delta & ReAct symmetrisch ein-/ausschalten")

                Button(action: { withAnimation(.easeOut(duration: 0.16)) { controller.showOptions.toggle() } }) {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(controller.isLoadingModel ? Color.orange : (controller.isSelectedModelLoaded ? Color.green : Color.secondary.opacity(0.5)))
                            .frame(width: 6, height: 6)
                        Text(shortModelName)
                            .font(.system(size: 11, design: .monospaced))
                            .lineLimit(1)
                        Image(systemName: controller.showOptions ? "chevron.up" : "chevron.down")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background(.primary.opacity(0.07), in: Capsule())
                }
                .buttonStyle(.plain)
                .help("Modell & Optionen")

                if !controller.isSelectedModelLoaded && !controller.isRunning {
                    Button(action: { controller.loadSelectedModel() }) {
                        if controller.isLoadingModel {
                            ProgressView().controlSize(.mini)
                        } else {
                            Text(controller.isSelectedModelCached ? "Laden" : "Download")
                                .font(.system(size: 10.5, weight: .medium))
                        }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    .disabled(controller.isLoadingModel)
                    .help("Modell vorab herunterladen & in den Speicher laden")
                }

                Spacer()

                if let cmp = controller.comparisonBadge {
                    Text(cmp)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.green.opacity(0.16), in: Capsule())
                        .foregroundStyle(Color.green)
                }

                Button(action: { controller.toggleArena() }) {
                    Image(systemName: "shield.lefthalf.filled")
                        .font(.system(size: 11.5))
                        .foregroundStyle(controller.isArenaRunning ? Color.orange : Color.secondary)
                }
                .buttonStyle(.borderless)
                .help(controller.isArenaRunning ? "Dialog Arena stoppen" : "Dialog Arena starten (60s)")

                Button(action: { withAnimation(.easeOut(duration: 0.16)) { controller.showLog.toggle() } }) {
                    Image(systemName: "ant")
                        .font(.system(size: 11.5))
                        .foregroundStyle(controller.showLog ? Color.accentColor : Color.secondary)
                }
                .buttonStyle(.borderless)
                .help("Debug-Log & Step-Frames ein-/ausblenden")

                Button(action: { controller.openDebugFolder() }) {
                    Image(systemName: "folder")
                        .font(.system(size: 11.5))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .help("logs/-Ordner öffnen")

                Button(action: onHide) {
                    Image(systemName: "xmark")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .keyboardShortcut(.escape, modifiers: [])
                .help("Overlay ausblenden (Esc)")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)

            // Expandable Model & Options Panel
            if controller.showOptions {
                Divider().opacity(0.35)
                optionsPanel
            }

            // Non-permission error notice
            if let err = controller.errorMessage, controller.screenCaptureOK || !err.contains("Bildschirmaufnahme") {
                Divider().opacity(0.35)
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    Text(err)
                        .font(.system(size: 11.5))
                        .textSelection(.enabled)
                    Spacer()
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color.orange.opacity(0.14))
            }

            // Dynamic Steps Feed (expands smoothly only when running or after a run)
            if !controller.steps.isEmpty || controller.isRunning || controller.isLoadingModel {
                Divider().opacity(0.35)
                stepsFeed
            }

            // Expandable Debug Inspector (Step Frame Thumbnails + Monospace Log)
            if controller.showLog {
                Divider().opacity(0.35)
                debugInspector
            }
        }
        .frame(width: 580)
        .fixedSize(horizontal: false, vertical: true)
        .background(
            ZStack {
                GlassBackground()
                Color(nsColor: .windowBackgroundColor).opacity(0.84)
            }
        )
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(.primary.opacity(0.16), lineWidth: 1)
        )
        .background(
            GeometryReader { geo in
                Color.clear.preference(key: ContentHeightKey.self, value: geo.size.height)
            }
        )
        .onPreferenceChange(ContentHeightKey.self) { h in
            onHeightChange(h)
        }
        .onAppear { promptFocused = true }
    }

    private var optionsPanel: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Picker("Modell", selection: $controller.selectedModel) {
                    ForEach(controller.models) { m in
                        Text(m.displayLabel).tag(m.id)
                    }
                }
                .labelsHidden()
                .controlSize(.small)
                .disabled(controller.isRunning || controller.isLoadingModel || controller.useCustomModel)

                Button(action: { controller.loadSelectedModel() }) {
                    if controller.isLoadingModel {
                        Text("Lädt…")
                    } else if controller.isSelectedModelLoaded {
                        Label("Bereit", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    } else {
                        Text(controller.isSelectedModelCached ? "Laden" : "Download")
                    }
                }
                .controlSize(.small)
                .disabled(controller.isRunning || controller.isLoadingModel || controller.isSelectedModelLoaded)
            }

            HStack(spacing: 12) {
                Toggle("Dry Run", isOn: $controller.dryRun)
                    .toggleStyle(.checkbox)
                    .controlSize(.small)
                    .disabled(controller.isRunning)
                Toggle("Custom HF", isOn: $controller.useCustomModel)
                    .toggleStyle(.checkbox)
                    .controlSize(.small)
                    .disabled(controller.isRunning)
                Spacer()
                Button("Beenden", role: .destructive, action: onQuit)
                    .buttonStyle(.borderless)
                    .font(.system(size: 11))
                    .foregroundStyle(.red)
            }

            if controller.useCustomModel {
                HStack(spacing: 6) {
                    TextField("mlx-community/Qwen3.5-27B-MLX-4bit", text: $controller.customModelID)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .font(.system(size: 11.5, design: .monospaced))
                        .disabled(controller.isRunning || controller.isLoadingModel)
                    Button("Laden") { controller.loadSelectedModel() }
                        .controlSize(.small)
                        .disabled(controller.isRunning || controller.isLoadingModel || controller.customModelID.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(.primary.opacity(0.03))
    }

    private var stepsFeed: some View {
        VStack(spacing: 0) {
            if !controller.steps.isEmpty {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 0) {
                            ForEach(controller.steps) { item in
                                StepRow(item: item, showDetails: controller.showLog)
                                    .id(item.id)
                                    .padding(.horizontal, 14)
                                    .padding(.vertical, 6)
                                Divider().opacity(0.22).padding(.leading, 38)
                            }
                        }
                    }
                    .frame(maxHeight: min(CGFloat(controller.steps.count) * (controller.showLog ? 54 : 34) + 8, 220))
                    .onChange(of: controller.steps.count) {
                        if let last = controller.steps.last {
                            withAnimation(.easeOut(duration: 0.15)) {
                                proxy.scrollTo(last.id, anchor: .bottom)
                            }
                        }
                    }
                }
            }

            HStack(spacing: 7) {
                if controller.isRunning || controller.isLoadingModel {
                    ProgressView().controlSize(.mini)
                } else {
                    Circle().fill(Color.green).frame(width: 6, height: 6)
                }
                Text(controller.summaryText ?? controller.statusLine)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
                Text("Not-Aus: 2× Esc / Ecke oben links")
                    .font(.system(size: 10))
                    .foregroundStyle(.tertiary)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 7)
        }
    }

    private var debugInspector: some View {
        VStack(spacing: 0) {
            let frameSteps = controller.steps.filter { $0.framePath != nil }
            if !frameSteps.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(frameSteps) { item in
                            if let path = item.framePath, let nsImg = NSImage(contentsOfFile: path) {
                                Button(action: { controller.openFrame(path) }) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Image(nsImage: nsImg)
                                            .resizable()
                                            .aspectRatio(16 / 9, contentMode: .fill)
                                            .frame(width: 116, height: 65)
                                            .clipped()
                                            .cornerRadius(6)
                                            .overlay(
                                                RoundedRectangle(cornerRadius: 6)
                                                    .stroke(item.view == "Delta" ? Color.green.opacity(0.8) : Color.primary.opacity(0.2), lineWidth: 1.2)
                                            )
                                        Text("S\(item.step) · \(item.view) · \(item.totalMs)ms")
                                            .font(.system(size: 9.5, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                            .lineLimit(1)
                                    }
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                }
                Divider().opacity(0.25)
            }
            ScrollView {
                Text(controller.logLines.isEmpty ? "Noch keine Log-Einträge (logs/vision-harness.log)" : controller.logLines.joined(separator: "\n"))
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                    .padding(10)
            }
            .frame(height: 96)
            .background(.primary.opacity(0.04))
        }
    }

    private var permissionBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: "lock.shield")
                .foregroundStyle(.orange)
            VStack(alignment: .leading, spacing: 1) {
                Text("macOS-Berechtigungen erforderlich")
                    .font(.system(size: 11.5, weight: .semibold))
                Text("Bildschirmaufnahme & Bedienungshilfen einmalig freigeben.")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if !controller.screenCaptureOK {
                Button("Bildschirmaufnahme") { controller.openPrivacyPane("Privacy_ScreenCapture") }
                    .controlSize(.small)
            }
            if !controller.accessibilityOK {
                Button("Bedienungshilfen") {
                    let opts = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
                    _ = AXIsProcessTrustedWithOptions(opts)
                    controller.openPrivacyPane("Privacy_Accessibility")
                }
                .controlSize(.small)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(Color.orange.opacity(0.10))
    }
}

struct StepRow: View {
    let item: StepItem
    let showDetails: Bool

    private var badgeColor: Color {
        item.view == "Delta" ? .green : (item.view == "ReAct" ? .orange : .accentColor)
    }

    var body: some View {
        HStack(spacing: 9) {
            Image(systemName: item.symbolName)
                .font(.system(size: 12))
                .foregroundStyle(item.actionKind == "done" ? Color.green : Color.accentColor)
                .frame(width: 16)

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(item.actionSummary)
                        .font(.system(size: 12.5, weight: .medium, design: .monospaced))
                        .lineLimit(1)
                    Text(item.view)
                        .font(.system(size: 9.5, weight: .semibold))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(badgeColor.opacity(0.15), in: Capsule())
                        .foregroundStyle(badgeColor)
                    if item.dryRun {
                        Text("Dry")
                            .font(.system(size: 9.5, weight: .medium))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(.quaternary, in: Capsule())
                            .foregroundStyle(.secondary)
                    }
                }
                if showDetails {
                    Text("\(item.crop) · \(item.visionTokens)v/\(item.outTokens)o  (Enc \(item.encodeMs) · Pre \(item.prefillMs) · Dec \(item.decodeMs))")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    if !item.rawOutput.isEmpty && item.rawOutput != item.actionSummary {
                        Text("raw: \(item.rawOutput)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.tertiary)
                            .lineLimit(1)
                    }
                }
            }

            Spacer()

            Text("\(item.visionTokens) tok")
                .font(.system(size: 10.5, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(.tertiary)

            Text("\(item.totalMs) ms")
                .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(.primary)
                .frame(minWidth: 52, alignment: .trailing)

            if let path = item.framePath {
                Button(action: { NSWorkspace.shared.open(URL(fileURLWithPath: path)) }) {
                    Image(systemName: "photo")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .help("Frame öffnen")
            }
        }
    }
}
