import AppKit
import QuartzCore

// OXIL Web Design System tokens (inverted archival ink/paper on true hardware-black notch)
enum OxilDS {
    static let paper = NSColor(srgbRed: 0.945, green: 0.933, blue: 0.906, alpha: 1.0)     // #f1eee7
    static let muted = NSColor(srgbRed: 0.608, green: 0.596, blue: 0.561, alpha: 1.0)     // #9b988f
    static let faint = NSColor(srgbRed: 0.945, green: 0.933, blue: 0.906, alpha: 0.42)
    static let hairline = NSColor(srgbRed: 0.945, green: 0.933, blue: 0.906, alpha: 0.11)
    static let hairlineStrong = NSColor(srgbRed: 0.945, green: 0.933, blue: 0.906, alpha: 0.18)
    static let accent = NSColor(srgbRed: 0.918, green: 0.306, blue: 0.075, alpha: 1.0)    // #ea4e13
}

/// Exact geometric `O+X` OXIL monogram (`356 x 356` viewBox) used as the closed-wing brand mark
/// and live GPU activity indicator (`#f1eee7` idle, `#ea4e13` pulsing when active/alert).
final class OxilMonogramView: NSView {
    let markLayer = CAShapeLayer()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        markLayer.fillColor = OxilDS.faint.cgColor
        layer?.addSublayer(markLayer)
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func setFillColor(_ color: NSColor) {
        markLayer.fillColor = color.cgColor
    }

    override func layout() {
        super.layout()
        let side = min(bounds.width, bounds.height)
        guard side > 0 else { return }
        let scale = side / 356.0
        let ox = (bounds.width - side) / 2.0
        let oy = (bounds.height - side) / 2.0
        let p = CGMutablePath()

        func addPoly(_ coords: [(CGFloat, CGFloat)]) {
            guard let first = coords.first else { return }
            p.move(to: CGPoint(x: ox + first.0 * scale, y: oy + (356.0 - first.1) * scale))
            for c in coords.dropFirst() {
                p.addLine(to: CGPoint(x: ox + c.0 * scale, y: oy + (356.0 - c.1) * scale))
            }
            p.closeSubpath()
        }

        addPoly([(64, 0), (252, 0), (252, 72), (94, 72), (72, 94), (72, 252), (0, 252), (0, 64)])
        addPoly([(356, 104), (356, 292), (292, 356), (104, 356), (104, 284), (262, 284), (284, 262), (284, 104)])
        addPoly([
            (132, 102), (178, 148), (224, 102), (254, 132),
            (208, 178), (254, 224), (224, 254), (178, 208),
            (132, 254), (102, 224), (148, 178), (102, 132),
        ])

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        markLayer.frame = bounds
        markLayer.path = p
        CATransaction.commit()
    }
}

/// Exact horizontal OXIL lockup (`O+X` monogram + canonical chamfered `O X I L` wordmark)
/// from `oxil-web/public/oxil-lockup-dark.svg` (`1748 x 356` viewBox, `evenOdd` fill rule).
final class OxilLockupView: NSView {
    private let markLayer = CAShapeLayer()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        markLayer.fillColor = OxilDS.paper.cgColor
        markLayer.fillRule = .evenOdd
        layer?.addSublayer(markLayer)
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func layout() {
        super.layout()
        guard bounds.width > 0, bounds.height > 0 else { return }
        let scale = min(bounds.width / 1748.0, bounds.height / 356.0)
        let oy = (bounds.height - 356.0 * scale) / 2.0
        let p = CGMutablePath()

        func addPoly(_ coords: [(CGFloat, CGFloat)], dx: CGFloat = 0) {
            guard let first = coords.first else { return }
            p.move(to: CGPoint(x: (first.0 + dx) * scale, y: oy + (356.0 - first.1) * scale))
            for c in coords.dropFirst() {
                p.addLine(to: CGPoint(x: (c.0 + dx) * scale, y: oy + (356.0 - c.1) * scale))
            }
            p.closeSubpath()
        }

        // O+X Monogram (356x356)
        addPoly([(64, 0), (252, 0), (252, 72), (94, 72), (72, 94), (72, 252), (0, 252), (0, 64)])
        addPoly([(356, 104), (356, 292), (292, 356), (104, 356), (104, 284), (262, 284), (284, 262), (284, 104)])
        addPoly([
            (132, 102), (178, 148), (224, 102), (254, 132),
            (208, 178), (254, 224), (224, 254), (178, 208),
            (132, 254), (102, 224), (148, 178), (102, 132),
        ])

        // Canonical OXIL Wordmark (+468u architectural offset)
        let wx: CGFloat = 468
        addPoly([(64, 0), (246, 0), (310, 64), (310, 292), (246, 356), (64, 356), (0, 292), (0, 64)], dx: wx)
        addPoly([(112, 76), (198, 76), (234, 112), (234, 244), (198, 280), (112, 280), (76, 244), (76, 112)], dx: wx)
        addPoly([
            (356, 0), (456, 0), (521, 106), (586, 0), (686, 0), (686, 54),
            (574, 178), (686, 302), (686, 356), (586, 356), (521, 250),
            (456, 356), (356, 356), (356, 302), (468, 178), (356, 54),
        ], dx: wx)
        addPoly([(758, 0), (846, 0), (872, 26), (872, 330), (846, 356), (758, 356), (732, 330), (732, 26)], dx: wx)
        addPoly([
            (944, 0), (1012, 0), (1038, 26), (1038, 234), (1064, 260),
            (1254, 260), (1280, 286), (1280, 330), (1254, 356), (944, 356), (918, 330), (918, 26),
        ], dx: wx)

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        markLayer.frame = bounds
        markLayer.path = p
        CATransaction.commit()
    }
}

/// Editorial minimal ghost button (4px radius matching `oxil.dev`, tactile scale 0.97 press).
final class EditorialButton: NSView {
    private let label = NSTextField(labelWithString: "")
    private let dot = CALayer()
    private var action: (() -> Void)?
    private var hovered = false
    private var toggled = false
    private var showDot = false

    init(title: String, showDot: Bool = false, action: @escaping () -> Void) {
        self.showDot = showDot
        self.action = action
        super.init(frame: .zero)
        wantsLayer = true
        layer?.cornerRadius = 4
        layer?.borderWidth = 0.75
        layer?.borderColor = OxilDS.hairline.cgColor
        layer?.backgroundColor = NSColor.clear.cgColor

        if showDot {
            dot.cornerRadius = 2.5
            dot.backgroundColor = OxilDS.faint.cgColor
            layer?.addSublayer(dot)
        }

        label.stringValue = title
        label.font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .medium)
        label.textColor = OxilDS.muted
        label.alignment = .center
        addSubview(label)
        updateTrackingAreas()
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func setToggled(_ on: Bool) {
        toggled = on
        dot.backgroundColor = on ? OxilDS.accent.cgColor : OxilDS.faint.cgColor
        refreshStyle()
    }

    private func refreshStyle() {
        let active = toggled || hovered
        label.textColor = active ? OxilDS.paper : OxilDS.muted
        layer?.borderColor = active ? OxilDS.hairlineStrong.cgColor : OxilDS.hairline.cgColor
        layer?.backgroundColor = OxilDS.paper.withAlphaComponent(toggled ? 0.08 : (hovered ? 0.05 : 0.0)).cgColor
    }

    override func layout() {
        super.layout()
        if showDot {
            dot.frame = CGRect(x: 7, y: (bounds.height - 5) / 2, width: 5, height: 5)
            label.frame = CGRect(x: 14, y: (bounds.height - 13) / 2, width: bounds.width - 19, height: 13)
        } else {
            label.frame = CGRect(x: 4, y: (bounds.height - 13) / 2, width: bounds.width - 8, height: 13)
        }
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(
            rect: bounds, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self, userInfo: nil
        ))
    }

    override func mouseEntered(with event: NSEvent) { hovered = true; refreshStyle() }
    override func mouseExited(with event: NSEvent) { hovered = false; refreshStyle() }
    override func mouseDown(with event: NSEvent) { animateScale(0.97, duration: 0.08) }

    override func mouseUp(with event: NSEvent) {
        animateScale(1.0, duration: 0.14)
        if bounds.contains(convert(event.locationInWindow, from: nil)) { action?() }
    }

    private func animateScale(_ s: CGFloat, duration: Double) {
        guard let l = layer else { return }
        var t = CATransform3DIdentity
        t = CATransform3DTranslate(t, bounds.midX, bounds.midY, 0)
        t = CATransform3DScale(t, s, s, 1)
        t = CATransform3DTranslate(t, -bounds.midX, -bounds.midY, 0)
        CATransaction.begin()
        CATransaction.setAnimationDuration(duration)
        CATransaction.setAnimationTimingFunction(CAMediaTimingFunction(controlPoints: 0.23, 1.0, 0.32, 1.0))
        l.transform = t
        CATransaction.commit()
    }
}

/// Borderless architectural metric column (pure monochrome typography, tabular digits).
final class MetricCellView: NSView {
    private let titleLbl = NSTextField(labelWithString: "")
    private let valueLbl = NSTextField(labelWithString: "—")
    private let subLbl = NSTextField(labelWithString: "")
    private let leftPad: CGFloat

    init(title: String, flushLeft: Bool = false) {
        self.leftPad = flushLeft ? 0 : 10
        super.init(frame: .zero)
        wantsLayer = true
        titleLbl.stringValue = title
        titleLbl.font = NSFont.monospacedSystemFont(ofSize: 8.5, weight: .medium)
        titleLbl.textColor = OxilDS.faint

        valueLbl.font = NSFont.monospacedDigitSystemFont(ofSize: 15.0, weight: .semibold)
        valueLbl.textColor = OxilDS.paper

        subLbl.font = NSFont.monospacedDigitSystemFont(ofSize: 9.0, weight: .regular)
        subLbl.textColor = OxilDS.muted

        [titleLbl, valueLbl, subLbl].forEach { addSubview($0) }
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func set(value: String, sub: String, highlight: Bool = false) {
        valueLbl.stringValue = value
        subLbl.stringValue = sub
        valueLbl.textColor = highlight ? OxilDS.accent : OxilDS.paper
        subLbl.textColor = highlight ? OxilDS.paper.withAlphaComponent(0.75) : OxilDS.muted
    }

    override func layout() {
        super.layout()
        let w = max(10, bounds.width - leftPad - 6)
        titleLbl.frame = CGRect(x: leftPad, y: bounds.height - 13, width: w, height: 11)
        valueLbl.frame = CGRect(x: leftPad, y: bounds.height - 33, width: w, height: 19)
        subLbl.frame = CGRect(x: leftPad, y: 2, width: w, height: 12)
    }
}

/// Borderless monochrome hairline sparkline (switches to surgical `#ea4e13` only while live).
final class SparklineView: NSView {
    private let lineLayer = CAShapeLayer()
    private let fillLayer = CAShapeLayer()
    private let label = NSTextField(labelWithString: "TOK/S")
    private var samples: [Double] = []
    private var isLive = false

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        lineLayer.fillColor = NSColor.clear.cgColor
        lineLayer.lineWidth = 1.35
        lineLayer.lineJoin = .round
        lineLayer.lineCap = .round
        layer?.addSublayer(fillLayer)
        layer?.addSublayer(lineLayer)

        label.font = NSFont.monospacedSystemFont(ofSize: 8.5, weight: .medium)
        label.textColor = OxilDS.faint
        addSubview(label)
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func update(samples: [Double], caption: String, live: Bool) {
        self.samples = samples
        self.isLive = live
        label.stringValue = caption
        let c = live ? OxilDS.accent : OxilDS.paper.withAlphaComponent(0.72)
        lineLayer.strokeColor = c.cgColor
        fillLayer.fillColor = c.withAlphaComponent(live ? 0.14 : 0.07).cgColor
        redrawPath()
    }

    override func layout() {
        super.layout()
        label.frame = CGRect(x: 0, y: bounds.height - 11, width: bounds.width, height: 11)
        redrawPath()
    }

    private func redrawPath() {
        let baseY: CGFloat = 14.0
        if samples.count < 2 {
            let flat = CGMutablePath()
            flat.move(to: CGPoint(x: 0, y: baseY))
            flat.addLine(to: CGPoint(x: bounds.width, y: baseY))
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            lineLayer.strokeColor = OxilDS.hairline.cgColor
            lineLayer.path = flat
            fillLayer.path = nil
            CATransaction.commit()
            return
        }
        let rawMin = samples.min() ?? 0.0
        let rawMax = samples.max() ?? 10.0
        let padLo = max(0.0, rawMin * 0.85)
        let padHi = max(padLo + 6.0, rawMax * 1.06)
        let span = padHi - padLo
        let padBottom: CGFloat = 4
        let plotW = max(1, bounds.width - 2)
        let plotH = max(4, bounds.height - 18)
        let stepX = plotW / CGFloat(samples.count - 1)

        let line = CGMutablePath()
        let area = CGMutablePath()
        for (idx, v) in samples.enumerated() {
            let x = 1 + CGFloat(idx) * stepX
            let norm = min(1.0, max(0.0, (v - padLo) / span))
            let y = padBottom + CGFloat(norm) * plotH
            if idx == 0 {
                line.move(to: CGPoint(x: x, y: y))
                area.move(to: CGPoint(x: x, y: padBottom))
                area.addLine(to: CGPoint(x: x, y: y))
            } else {
                line.addLine(to: CGPoint(x: x, y: y))
                area.addLine(to: CGPoint(x: x, y: y))
            }
        }
        area.addLine(to: CGPoint(x: 1 + CGFloat(samples.count - 1) * stepX, y: padBottom))
        area.closeSubpath()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let c = isLive ? OxilDS.accent : OxilDS.paper.withAlphaComponent(0.68)
        lineLayer.strokeColor = c.cgColor
        fillLayer.fillColor = c.withAlphaComponent(isLive ? 0.14 : 0.06).cgColor
        lineLayer.path = line
        fillLayer.path = area
        CATransaction.commit()
    }
}
