import AppKit
import QuartzCore

final class NotchPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

final class NotchAppController: NSObject, NSApplicationDelegate {
    private let host: String
    private let port: Int
    private let demoMode: Bool
    private var activeOnly: Bool
    private var pinned: Bool = false
    private var expanded: Bool = false
    private var lastSnapshot = NotchSnapshot()

    private var panel: NotchPanel!
    private var content: NotchContentView!
    private var poller: MetricsPoller!
    private var hoverTimer: DispatchWorkItem?
    private var leaveTimer: DispatchWorkItem?
    private var pointerTimer: Timer?
    private var localMonitor: Any?
    private var morphGeneration: Int = 0
    private let preferredScreen: String
    private var currentScreen: NSScreen?
    private var notchWidth: CGFloat = 200
    private var notchHeight: CGFloat = 34
    private var hasHardwareNotch: Bool = true
    private let pidPath: String

    init(host: String, port: Int, activeOnly: Bool, demoMode: Bool, preferredScreen: String = "auto") {
        self.host = host
        self.port = port
        self.activeOnly = activeOnly
        self.demoMode = demoMode
        self.preferredScreen = preferredScreen
        let stateDir = ProcessInfo.processInfo.environment["OXIL_STATE_DIR"]
            ?? (NSHomeDirectory() as NSString).appendingPathComponent(".cache/oxil")
        self.pidPath = (stateDir as NSString).appendingPathComponent("notch.pid")
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        writePidFile()
        detectScreen()
        setupPanel()
        setupMonitors()

        poller = MetricsPoller(host: host, port: port, demoMode: demoMode)
        poller.onUpdate = { [weak self] snap in
            self?.handleSnapshot(snap)
        }
        poller.start()

        NotificationCenter.default.addObserver(
            self,
            selector: #selector(screenChanged),
            name: NSApplication.didChangeScreenParametersNotification,
            object: nil
        )
    }

    func applicationWillTerminate(_ notification: Notification) {
        poller?.stop()
        pointerTimer?.invalidate()
        pointerTimer = nil
        if let m = localMonitor { NSEvent.removeMonitor(m) }
        try? FileManager.default.removeItem(atPath: pidPath)
    }

    private func writePidFile() {
        let dir = (pidPath as NSString).deletingLastPathComponent
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try? "\(ProcessInfo.processInfo.processIdentifier)\n".write(toFile: pidPath, atomically: true, encoding: .utf8)
    }

    @objc private func screenChanged() {
        detectScreen()
        applyGeometry(expanded: expanded, animated: false)
    }

    private func detectScreen() {
        // Default ("auto"): use the primary macOS display (built-in MacBook when solo/primary,
        // or external monitor when external-primary / clamshell) so the notch stays where you work.
        // `--screen built-in` forces the physical notched display if present.
        let notched = NSScreen.screens.first { s in
            s.safeAreaInsets.top > 0 && s.auxiliaryTopLeftArea != nil && s.auxiliaryTopRightArea != nil
        }
        let primary = NSScreen.screens.first ?? NSScreen.main
        let screen: NSScreen? = (preferredScreen == "built-in") ? (notched ?? primary) : primary
        currentScreen = screen
        guard let screen else { return }
        if let left = screen.auxiliaryTopLeftArea, let right = screen.auxiliaryTopRightArea, screen.safeAreaInsets.top > 0 {
            hasHardwareNotch = true
            notchWidth = max(160, screen.frame.width - left.width - right.width)
            notchHeight = max(32, screen.safeAreaInsets.top)
        } else {
            // Simulated top-glued notch (boring.notch style) matching exact macOS menu bar height
            // on external monitors, Mac Studio, Mac mini, and non-notch MacBooks.
            hasHardwareNotch = false
            notchWidth = 0
            let menuBarH = screen.frame.maxY - screen.visibleFrame.maxY
            notchHeight = (menuBarH >= 20 && menuBarH <= 44) ? menuBarH : 26
        }
    }

    private func setupPanel() {
        let initialRect = frameFor(expanded: false)
        panel = NotchPanel(
            contentRect: initialRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.level = NSWindow.Level(rawValue: NSWindow.Level.mainMenu.rawValue + 3)
        panel.collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle, .fullScreenAuxiliary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.ignoresMouseEvents = false
        panel.acceptsMouseMovedEvents = true
        panel.isMovable = false

        content = NotchContentView(frame: CGRect(origin: .zero, size: initialRect.size))
        content.hasHardwareNotch = hasHardwareNotch
        content.hardwareNotchWidth = notchWidth
        content.hardwareNotchHeight = notchHeight
        content.setToggles(activeOnly: activeOnly, pinned: pinned)
        content.onHoverChanged = { [weak self] inside in
            self?.handleHoverSignal(inside: inside)
        }
        content.onToggleActiveOnly = { [weak self] in
            guard let self else { return }
            self.activeOnly.toggle()
            self.content.setToggles(activeOnly: self.activeOnly, pinned: self.pinned)
            self.refreshVisibility()
        }
        content.onTogglePin = { [weak self] in
            guard let self else { return }
            self.pinned.toggle()
            self.content.setToggles(activeOnly: self.activeOnly, pinned: self.pinned)
            if self.pinned { self.setExpanded(true) }
        }
        content.onOpenLogs = {
            let logPath = (NSHomeDirectory() as NSString).appendingPathComponent(".cache/oxil-hypic/server.log")
            NSWorkspace.shared.open(URL(fileURLWithPath: logPath))
        }
        content.onRestartServer = { [weak self] in
            guard let self else { return }
            let h = self.host
            let pNum = self.port
            DispatchQueue.global(qos: .userInitiated).async {
                let proc = Process()
                let execDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
                let sibling = execDir.appendingPathComponent("oxil").path
                let brewBin = "/opt/homebrew/bin/oxil"
                var args: [String] = []
                if FileManager.default.isExecutableFile(atPath: sibling) {
                    proc.executableURL = URL(fileURLWithPath: sibling)
                } else if FileManager.default.isExecutableFile(atPath: brewBin) {
                    proc.executableURL = URL(fileURLWithPath: brewBin)
                } else {
                    proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
                    args.append("oxil")
                }
                if h != "127.0.0.1" { args += ["--host", h] }
                if pNum != 8080 { args += ["--port", "\(pNum)"] }
                args.append("restart")
                proc.arguments = args
                try? proc.run()
            }
        }
        content.onQuit = { NSApp.terminate(nil) }

        panel.contentView = content
        panel.orderFrontRegardless()
        applyGeometry(expanded: false, animated: false)
    }

    private func setupMonitors() {
        // Snappy 25 ms pointer check catches the physical camera dead-zone & active-only wakeups
        // across every Space/fullscreen app without requiring macOS Accessibility permissions.
        pointerTimer = Timer.scheduledTimer(withTimeInterval: 0.025, repeats: true) { [weak self] _ in
            self?.checkPointerHover()
        }
        if let t = pointerTimer {
            RunLoop.main.add(t, forMode: .common)
        }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: [.leftMouseDown]) { [weak self] ev in
            guard let self else { return ev }
            if !self.expanded && self.hoverTriggerRect().contains(NSEvent.mouseLocation) {
                self.hoverTimer?.cancel()
                self.hoverTimer = nil
                self.setExpanded(true)
            }
            return ev
        }
    }

    private func handleHoverSignal(inside: Bool) {
        if inside {
            leaveTimer?.cancel()
            leaveTimer = nil
            if !expanded && hoverTimer == nil {
                let work = DispatchWorkItem { [weak self] in
                    guard let self else { return }
                    self.hoverTimer = nil
                    if self.hoverTriggerRect().contains(NSEvent.mouseLocation) {
                        self.setExpanded(true)
                    }
                }
                hoverTimer = work
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.055, execute: work)
            }
        } else {
            checkPointerHover()
        }
    }

    private func checkPointerHover() {
        let loc = NSEvent.mouseLocation
        let hitZone = expanded ? expandedHitRect() : hoverTriggerRect()
        let inside = hitZone.contains(loc)

        if inside {
            leaveTimer?.cancel()
            leaveTimer = nil
            if !expanded && hoverTimer == nil {
                let work = DispatchWorkItem { [weak self] in
                    guard let self else { return }
                    self.hoverTimer = nil
                    if self.hoverTriggerRect().contains(NSEvent.mouseLocation) {
                        self.setExpanded(true)
                    }
                }
                hoverTimer = work
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.055, execute: work)
            }
        } else {
            hoverTimer?.cancel()
            hoverTimer = nil
            if expanded && !pinned && leaveTimer == nil {
                let work = DispatchWorkItem { [weak self] in
                    guard let self else { return }
                    self.leaveTimer = nil
                    if !self.expandedHitRect().contains(NSEvent.mouseLocation) {
                        self.setExpanded(false)
                    }
                }
                leaveTimer = work
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.14, execute: work)
            }
        }
    }

    private func closedPillWidth() -> CGFloat {
        hasHardwareNotch ? (notchWidth + 80 * 2 + 12) : 196
    }

    private func hoverTriggerRect() -> CGRect {
        guard let s = currentScreen else { return panel.frame }
        let w = closedPillWidth() + 16
        let h = notchHeight + 10
        return CGRect(x: s.frame.midX - w / 2, y: s.frame.maxY - h, width: w, height: h)
    }

    private func expandedHitRect() -> CGRect {
        guard let s = currentScreen else { return panel.frame }
        let w: CGFloat = 492 + 18
        let topBarH: CGFloat = max(28, notchHeight)
        let h: CGFloat = topBarH + 152 + 14
        return CGRect(x: s.frame.midX - w / 2, y: s.frame.maxY - h, width: w, height: h)
    }

    private func frameFor(expanded exp: Bool) -> CGRect {
        guard let s = currentScreen else { return CGRect(x: 400, y: 700, width: 588, height: 34) }
        // Generous 48 pt side/bottom transparent margin on expanded canvas so the soft drop shadow
        // fades naturally to 0 alpha on bright/white wallpapers with zero rectangular clipping.
        let canvasW: CGFloat = 588
        let closedH: CGFloat = notchHeight
        let expandedH: CGFloat = max(28, notchHeight) + 196
        let h = exp ? expandedH : closedH
        return CGRect(
            x: round(s.frame.midX - canvasW / 2),
            y: round(s.frame.maxY - h),
            width: canvasW,
            height: h
        )
    }

    private func setExpanded(_ exp: Bool) {
        guard expanded != exp else { return }
        expanded = exp
        if exp {
            NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .now)
        }
        refreshVisibility()
        applyGeometry(expanded: exp, animated: !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion)
    }

    private func applyGeometry(expanded exp: Bool, animated: Bool) {
        morphGeneration += 1
        let gen = morphGeneration

        content.hasHardwareNotch = hasHardwareNotch
        content.hardwareNotchWidth = notchWidth
        content.hardwareNotchHeight = notchHeight
        content.closedWidth = closedPillWidth()
        content.expandedWidth = 492
        content.expandedHeight = max(28, notchHeight) + 152

        if exp {
            // Instant invisible canvas expansion (0 px shift of the top-glued closed shape),
            // followed immediately by a true 120 Hz GPU CASpringAnimation!
            let tall = frameFor(expanded: true)
            if panel.frame != tall {
                CATransaction.begin()
                CATransaction.setDisableActions(true)
                panel.setFrame(tall, display: false)
                content.frame = CGRect(origin: .zero, size: tall.size)
                content.isExpanded = false
                content.layoutSubtreeIfNeeded()
                CATransaction.commit()
            }
            content.animateMorph(toExpanded: true, reducedMotion: !animated) { [weak self] in
                guard let self, self.morphGeneration == gen else { return }
                self.content.closedContainer.isHidden = true
            }
        } else {
            // Spring back cleanly into the closed notch, then shrink the transparent window frame
            // once tucked in so zero pixels below the menu bar ever intercept clicks.
            content.animateMorph(toExpanded: false, reducedMotion: !animated) { [weak self] in
                guard let self, self.morphGeneration == gen, !self.expanded else { return }
                let short = self.frameFor(expanded: false)
                CATransaction.begin()
                CATransaction.setDisableActions(true)
                self.content.expandedContainer.isHidden = true
                self.content.closedContainer.isHidden = false
                self.panel.setFrame(short, display: false)
                self.content.frame = CGRect(origin: .zero, size: short.size)
                self.content.layoutSubtreeIfNeeded()
                CATransaction.commit()
            }
        }
    }

    private func handleSnapshot(_ snap: NotchSnapshot) {
        lastSnapshot = snap
        content.update(snapshot: snap)
        refreshVisibility()
    }

    private func refreshVisibility() {
        let busy = lastSnapshot.activeRequests > 0
            || lastSnapshot.prefillTotal > 0
            || lastSnapshot.activity == .alert
        let shouldShow = !activeOnly || expanded || pinned || busy
        let targetAlpha: CGFloat = shouldShow ? 1.0 : 0.0
        if abs(panel.alphaValue - targetAlpha) > 0.01 {
            NSAnimationContext.runAnimationGroup { ctx in
                ctx.duration = 0.18
                panel.animator().alphaValue = targetAlpha
            }
        }
    }
}

// CLI argument parsing: oxil-notch [--host 127.0.0.1] [--port 8080] [--active-only] [--demo] [--screen auto|built-in]
var host = ProcessInfo.processInfo.environment["OXIL_HOST"] ?? "127.0.0.1"
var port = Int(ProcessInfo.processInfo.environment["OXIL_PORT"] ?? "8080") ?? 8080
var activeOnly = false
var demoMode = false
var preferredScreen = "auto"

let args = CommandLine.arguments
var i = 1
while i < args.count {
    switch args[i] {
    case "--host":
        if i + 1 < args.count { host = args[i + 1]; i += 1 }
    case "--port":
        if i + 1 < args.count, let p = Int(args[i + 1]) { port = p; i += 1 }
    case "--screen":
        if i + 1 < args.count { preferredScreen = args[i + 1]; i += 1 }
    case "--active-only":
        activeOnly = true
    case "--demo":
        demoMode = true
    default:
        break
    }
    i += 1
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let controller = NotchAppController(
    host: host, port: port, activeOnly: activeOnly, demoMode: demoMode, preferredScreen: preferredScreen
)
app.delegate = controller

signal(SIGTERM) { _ in DispatchQueue.main.async { NSApp.terminate(nil) } }
signal(SIGINT) { _ in DispatchQueue.main.async { NSApp.terminate(nil) } }

app.run()
