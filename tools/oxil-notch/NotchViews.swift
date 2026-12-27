import AppKit
import QuartzCore

final class NotchContentView: NSView {
    let shapeLayer = CAShapeLayer()
    private let topSeamLayer = CALayer()
    let prefillLipTrack = CALayer()
    let prefillLipFill = CALayer()

    // Closed wing controls
    let closedContainer = NSView()
    private let monogramView = OxilMonogramView()
    private let leftModelLbl = NSTextField(labelWithString: "OXIL")
    private let rightMetricLbl = NSTextField(labelWithString: "OFF")
    private let batchBadge = NSTextField(labelWithString: "")

    // Expanded architectural card controls
    let expandedContainer = NSView()
    private let lockupView = OxilLockupView()
    private let expMetaLbl = NSTextField(labelWithString: "")
    private let expDot = CALayer()
    private let expStateLbl = NSTextField(labelWithString: "OFFLINE")
    private let expModelLbl = NSTextField(labelWithString: "Waiting for oxil-server…")

    private let ruleTop = CALayer()
    private let ruleBottom = CALayer()
    private let vRules = [CALayer(), CALayer(), CALayer()]

    private let tileDecode = MetricCellView(title: "DECODE", flushLeft: true)
    private let tilePrefill = MetricCellView(title: "PREFILL")
    private let tileTtft = MetricCellView(title: "TTFT")
    private let tileKv = MetricCellView(title: "KV CACHE")

    private let sparklineView = SparklineView()
    private let ramTitleLbl = NSTextField(labelWithString: "RAM")
    private let ramValueLbl = NSTextField(labelWithString: "0.0 / 64 GB")
    private let ramTrack = CALayer()
    private let ramFill = CALayer()
    private let swapLbl = NSTextField(labelWithString: "Swap 0 MB")
    private let thermalLbl = NSTextField(labelWithString: "Nominal")

    private var btnActiveOnly: EditorialButton!
    private var btnPin: EditorialButton!
    private var btnLogs: EditorialButton!
    private var btnRestart: EditorialButton!
    private var btnQuit: EditorialButton!

    var hasHardwareNotch: Bool = true
    var hardwareNotchWidth: CGFloat = 185
    var hardwareNotchHeight: CGFloat = 32
    var isExpanded: Bool = false
    var closedWidth: CGFloat = 357
    var expandedWidth: CGFloat = 492
    var expandedHeight: CGFloat = 184

    var onToggleActiveOnly: (() -> Void)?
    var onTogglePin: (() -> Void)?
    var onOpenLogs: (() -> Void)?
    var onRestartServer: (() -> Void)?
    var onQuit: (() -> Void)?
    var onHoverChanged: ((Bool) -> Void)?

    private var dotPulsing = false

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.masksToBounds = false

        shapeLayer.fillColor = NSColor.black.cgColor
        shapeLayer.strokeColor = NSColor.clear.cgColor
        shapeLayer.lineWidth = 0.75
        shapeLayer.shadowColor = NSColor.black.cgColor
        shapeLayer.shadowOffset = CGSize(width: 0, height: -5)
        shapeLayer.shadowRadius = 14
        shapeLayer.shadowOpacity = 0.0
        layer?.addSublayer(shapeLayer)

        // 1 px solid black strip glued to the screen bezel top edge (eliminates subpixel AA seam).
        topSeamLayer.backgroundColor = NSColor.black.cgColor
        layer?.addSublayer(topSeamLayer)

        prefillLipTrack.backgroundColor = OxilDS.hairline.cgColor
        prefillLipTrack.isHidden = true
        prefillLipFill.backgroundColor = OxilDS.accent.cgColor
        prefillLipTrack.addSublayer(prefillLipFill)
        layer?.addSublayer(prefillLipTrack)

        setupClosed()
        setupExpanded()
        updateTrackingAreas()
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(
            rect: bounds, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self, userInfo: nil
        ))
    }

    override func mouseEntered(with event: NSEvent) { onHoverChanged?(true) }
    override func mouseExited(with event: NSEvent) { onHoverChanged?(false) }

    private func setupClosed() {
        closedContainer.wantsLayer = true
        addSubview(closedContainer)

        leftModelLbl.font = NSFont.systemFont(ofSize: 11.0, weight: .medium)
        leftModelLbl.textColor = OxilDS.paper.withAlphaComponent(0.90)
        leftModelLbl.lineBreakMode = .byTruncatingTail

        rightMetricLbl.font = NSFont.monospacedDigitSystemFont(ofSize: 11.0, weight: .medium)
        rightMetricLbl.textColor = OxilDS.paper.withAlphaComponent(0.88)
        rightMetricLbl.alignment = .right

        batchBadge.font = NSFont.monospacedDigitSystemFont(ofSize: 9.0, weight: .semibold)
        batchBadge.textColor = OxilDS.paper.withAlphaComponent(0.92)
        batchBadge.alignment = .center
        batchBadge.wantsLayer = true
        batchBadge.layer?.cornerRadius = 3
        batchBadge.layer?.borderWidth = 0.75
        batchBadge.layer?.borderColor = OxilDS.hairlineStrong.cgColor
        batchBadge.layer?.backgroundColor = OxilDS.paper.withAlphaComponent(0.08).cgColor
        batchBadge.isHidden = true

        [monogramView, leftModelLbl, rightMetricLbl, batchBadge].forEach { closedContainer.addSubview($0) }
    }

    private func setupExpanded() {
        expandedContainer.wantsLayer = true
        expandedContainer.alphaValue = 0
        expandedContainer.isHidden = true
        addSubview(expandedContainer)

        expMetaLbl.font = NSFont.monospacedSystemFont(ofSize: 9.0, weight: .regular)
        expMetaLbl.textColor = OxilDS.faint
        expMetaLbl.alignment = .right

        expDot.cornerRadius = 3
        expandedContainer.layer?.addSublayer(expDot)

        expStateLbl.font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .medium)
        expStateLbl.alignment = .right
        expStateLbl.textColor = OxilDS.muted

        expModelLbl.font = NSFont.monospacedSystemFont(ofSize: 10.0, weight: .regular)
        expModelLbl.textColor = OxilDS.paper.withAlphaComponent(0.68)
        expModelLbl.lineBreakMode = .byTruncatingMiddle

        for rule in [ruleTop, ruleBottom] + vRules {
            rule.backgroundColor = OxilDS.hairline.cgColor
            expandedContainer.layer?.addSublayer(rule)
        }

        ramTitleLbl.font = NSFont.monospacedSystemFont(ofSize: 8.5, weight: .medium)
        ramTitleLbl.textColor = OxilDS.faint

        ramValueLbl.font = NSFont.monospacedDigitSystemFont(ofSize: 10.0, weight: .medium)
        ramValueLbl.textColor = OxilDS.paper
        ramValueLbl.alignment = .right

        ramTrack.backgroundColor = OxilDS.hairline.cgColor
        ramTrack.cornerRadius = 1.5
        ramFill.backgroundColor = OxilDS.paper.withAlphaComponent(0.85).cgColor
        ramFill.cornerRadius = 1.5
        ramTrack.addSublayer(ramFill)
        expandedContainer.layer?.addSublayer(ramTrack)

        swapLbl.font = NSFont.monospacedDigitSystemFont(ofSize: 9.5, weight: .regular)
        swapLbl.textColor = OxilDS.muted

        thermalLbl.font = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .regular)
        thermalLbl.textColor = OxilDS.faint
        thermalLbl.alignment = .right

        btnActiveOnly = EditorialButton(title: "Active", showDot: true) { [weak self] in self?.onToggleActiveOnly?() }
        btnPin = EditorialButton(title: "Pin", showDot: true) { [weak self] in self?.onTogglePin?() }
        btnLogs = EditorialButton(title: "Logs") { [weak self] in self?.onOpenLogs?() }
        btnRestart = EditorialButton(title: "Restart") { [weak self] in self?.onRestartServer?() }
        btnQuit = EditorialButton(title: "Quit") { [weak self] in self?.onQuit?() }

        [
            lockupView, expMetaLbl, expStateLbl, expModelLbl,
            tileDecode, tilePrefill, tileTtft, tileKv,
            sparklineView, ramTitleLbl, ramValueLbl, swapLbl, thermalLbl,
            btnActiveOnly, btnPin, btnLogs, btnRestart, btnQuit,
        ].forEach { expandedContainer.addSubview($0) }
    }

    func setToggles(activeOnly: Bool, pinned: Bool) {
        btnActiveOnly.setToggled(activeOnly)
        btnPin.setToggled(pinned)
    }

    func update(snapshot s: NotchSnapshot) {
        let isBusy = (s.activity == .decoding || s.activity == .prefilling)
        let isAlert = (s.activity == .alert)
        let dotColor: NSColor = (isBusy || isAlert) ? OxilDS.accent
            : (s.online ? OxilDS.paper.withAlphaComponent(0.85) : OxilDS.faint)

        monogramView.setFillColor(dotColor)
        expDot.backgroundColor = dotColor.cgColor
        updatePulse(active: isBusy)

        // Closed wings (strict monochrome + single #ea4e13 dot/lip when active)
        leftModelLbl.stringValue = s.online ? s.shortModel : "OXIL"
        if !s.online {
            rightMetricLbl.stringValue = "OFF"
            rightMetricLbl.textColor = OxilDS.faint
            batchBadge.isHidden = true
            prefillLipTrack.isHidden = true
        } else if s.activity == .prefilling {
            let pct = s.prefillRatio.map { "\(Int(($0 * 100).rounded()))%" } ?? "…"
            rightMetricLbl.stringValue = "PRE \(pct)"
            rightMetricLbl.textColor = OxilDS.paper
            batchBadge.isHidden = s.activeRequests <= 1
            batchBadge.stringValue = "B\(s.activeRequests)"
            prefillLipTrack.isHidden = isExpanded
            if let r = s.prefillRatio {
                prefillLipFill.frame = CGRect(x: 0, y: 0, width: prefillLipTrack.bounds.width * CGFloat(r), height: 1.5)
            }
        } else if s.activity == .decoding, let live = s.liveDecodeTokS {
            rightMetricLbl.stringValue = String(format: "%.1f t/s", live)
            rightMetricLbl.textColor = OxilDS.paper
            batchBadge.isHidden = s.activeRequests <= 1
            batchBadge.stringValue = "B\(s.activeRequests)"
            prefillLipTrack.isHidden = true
        } else {
            let ramTxt = String(format: "%.1fG", s.residentGB)
            rightMetricLbl.stringValue = s.swapDeltaMB >= 64 ? "\(ramTxt) SWP" : ramTxt
            rightMetricLbl.textColor = s.swapDeltaMB >= 64 ? OxilDS.accent : OxilDS.muted
            batchBadge.isHidden = true
            prefillLipTrack.isHidden = true
        }

        // Expanded header (canonical OXIL geometric lockup + monochrome tags)
        var meta: [String] = []
        if !s.version.isEmpty { meta.append("v\(s.version)") }
        if s.online && !s.backendLabel.isEmpty { meta.append(s.backendLabel) }
        if !s.modelFormat.isEmpty { meta.append(s.modelFormat) }
        expMetaLbl.stringValue = meta.joined(separator: " · ")

        switch s.activity {
        case .offline: expStateLbl.stringValue = "OFFLINE"
        case .idle: expStateLbl.stringValue = "READY"
        case .prefilling:
            let pct = s.prefillRatio.map { " \(Int(($0 * 100).rounded()))%" } ?? ""
            expStateLbl.stringValue = "PREFILL\(pct)"
        case .decoding:
            expStateLbl.stringValue = s.activeRequests > 1 ? "LIVE · B\(s.activeRequests)" : "DECODING"
        case .alert:
            expStateLbl.stringValue = s.gpuStalled ? "STALL" : "MEM \(s.memoryPressure.uppercased())"
        }
        expStateLbl.textColor = (isBusy || isAlert) ? OxilDS.accent : OxilDS.muted

        var modelLine = s.online ? s.modelName : "oxil-server stopped · run `oxil start`"
        var addons: [String] = []
        if s.dflashLoaded { addons.append("DFlash2") }
        if s.mtpLoaded { addons.append("MTP") }
        if s.visionLoaded && s.visionResident { addons.append("Vision") }
        if !addons.isEmpty { modelLine += " · \(addons.joined(separator: " + "))" }
        expModelLbl.stringValue = modelLine

        // 4 open metric columns
        if let dec = s.displayDecodeTokS {
            let sub = s.liveDecodeTokS != nil
                ? (s.activeRequests > 1 ? "\(s.activeRequests) agents" : "live")
                : (s.specAcceptLen.map { String(format: "AL %.2f", $0) } ?? "last")
            tileDecode.set(value: String(format: "%.1f", dec), sub: "\(sub) t/s", highlight: s.liveDecodeTokS != nil)
        } else {
            tileDecode.set(value: "—", sub: s.online ? "idle" : "offline")
        }

        if s.activity == .prefilling, s.prefillTotal > 0 {
            let pct = Int(((s.prefillRatio ?? 0) * 100).rounded())
            tilePrefill.set(
                value: "\(pct)%",
                sub: "\(Self.fmtTok(s.prefillDone))/\(Self.fmtTok(s.prefillTotal))",
                highlight: true
            )
        } else if let pre = s.lastPrefillTokS {
            let ctx = s.lastPromptTokens > 0 ? Self.fmtTok(s.lastPromptTokens) : "last"
            tilePrefill.set(value: "\(Int(pre.rounded()))", sub: "\(ctx) t/s")
        } else {
            tilePrefill.set(value: "—", sub: "prefill")
        }

        if let ttft = s.lastTtftMs {
            let txt = ttft >= 1000 ? String(format: "%.2fs", ttft / 1000.0) : "\(Int(ttft.rounded()))ms"
            tileTtft.set(value: txt, sub: Self.prettyCacheMode(s.lastCacheMode))
        } else {
            tileTtft.set(value: "—", sub: "ttft")
        }

        if s.online {
            if s.kvCacheMiB >= 0.5 {
                let kvTxt = s.kvCacheMiB >= 1024
                    ? String(format: "%.1fG", s.kvCacheMiB / 1024.0)
                    : String(format: "%.0fM", s.kvCacheMiB)
                tileKv.set(value: kvTxt, sub: s.kvMode.isEmpty ? "kv" : s.kvMode)
            } else {
                tileKv.set(value: s.kvMode.isEmpty ? "TQ4" : s.kvMode, sub: "1M ctx")
            }
        } else {
            tileKv.set(value: "—", sub: "kv")
        }

        // Sparkline
        let sparkCap = s.liveDecodeTokS != nil ? "LIVE STREAM · TOK/S" : "RECENT · TOK/S"
        sparklineView.update(samples: s.sparkline, caption: sparkCap, live: s.liveDecodeTokS != nil)

        // RAM & Swap
        let ramPct = min(1.0, max(0.0, s.residentGB / max(1.0, s.totalRamGB)))
        ramValueLbl.stringValue = String(format: "%.1f / %.0f GB", s.residentGB, s.totalRamGB)
        let warnRam = s.memoryPressure != "ok" || ramPct > 0.85
        ramFill.backgroundColor = (warnRam ? OxilDS.accent : OxilDS.paper.withAlphaComponent(0.85)).cgColor
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.20)
        ramFill.frame = CGRect(x: 0, y: 0, width: ramTrack.bounds.width * CGFloat(ramPct), height: 3)
        CATransaction.commit()

        let swapTxt = s.swapDeltaMB >= 1024
            ? String(format: "Swap +%.2f GB", s.swapDeltaMB / 1024.0)
            : String(format: "Swap +%.0f MB", s.swapDeltaMB)
        swapLbl.stringValue = swapTxt
        swapLbl.textColor = s.swapDeltaMB >= 64 ? OxilDS.accent : OxilDS.muted
        thermalLbl.stringValue = s.thermalState.capitalized
        needsLayout = true
    }

    func pillRect(expanded exp: Bool) -> CGRect {
        let b = bounds
        let w = min(b.width, exp ? expandedWidth : closedWidth)
        let h = exp ? min(b.height - 10, expandedHeight) : hardwareNotchHeight
        return CGRect(
            x: round((b.width - w) / 2.0),
            y: round(b.height - h),
            width: w,
            height: h
        )
    }

    func pathFor(expanded exp: Bool) -> CGPath {
        // Dynamic corner radius scaling matching Apple hardware / boring.notch proportions
        // on BOTH physical-notch MacBooks and simulated-notch external / Mac Studio displays:
        // closed (top 6, bottom 12-14) -> opened (top 19, bottom 24).
        let closedBottom: CGFloat = min(14, max(10, hardwareNotchHeight * 0.44))
        return Self.notchPath(
            in: pillRect(expanded: exp),
            earRadius: exp ? 19 : 6,
            bottomRadius: exp ? 24 : closedBottom,
            floatingPill: false
        )
    }

    /// Runs a 120 Hz CoreAnimation GPU spring morph on the notch silhouette + top-anchored content.
    func animateMorph(toExpanded exp: Bool, reducedMotion: Bool, completion: @escaping () -> Void) {
        isExpanded = exp
        needsLayout = true
        layoutSubtreeIfNeeded()

        let fromPath = shapeLayer.presentation()?.path ?? pathFor(expanded: !exp)
        let toPath = pathFor(expanded: exp)
        let toStroke = NSColor.clear.cgColor
        let toShadow: Float = exp ? 0.36 : 0.0

        if exp {
            expandedContainer.isHidden = false
            closedContainer.isHidden = false
        } else {
            closedContainer.isHidden = false
        }

        if reducedMotion {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            shapeLayer.removeAllAnimations()
            shapeLayer.path = toPath
            shapeLayer.strokeColor = toStroke
            shapeLayer.shadowOpacity = toShadow
            expandedContainer.layer?.removeAllAnimations()
            expandedContainer.layer?.transform = CATransform3DIdentity
            expandedContainer.alphaValue = exp ? 1.0 : 0.0
            closedContainer.alphaValue = exp ? 0.0 : 1.0
            CATransaction.commit()
            expandedContainer.isHidden = !exp
            closedContainer.isHidden = exp
            completion()
            return
        }

        // 1. Asymmetric 120 Hz GPU CASpringAnimation:
        //    - Open:  response ~0.42s, dampingFraction ~0.80 (soft organic bloom, subtle settle)
        //    - Close: response ~0.36s, dampingFraction  1.00 (critically damped, zero bounce)
        let pathSpring = CASpringAnimation(keyPath: "path")
        pathSpring.fromValue = fromPath
        pathSpring.toValue = toPath
        pathSpring.mass = 1.0
        pathSpring.stiffness = exp ? 224.0 : 305.0
        pathSpring.damping = exp ? 24.0 : 35.0
        pathSpring.initialVelocity = exp ? 0.8 : 0.0
        pathSpring.duration = pathSpring.settlingDuration

        let shadowAnim = CABasicAnimation(keyPath: "shadowOpacity")
        shadowAnim.fromValue = shapeLayer.presentation()?.shadowOpacity ?? shapeLayer.shadowOpacity
        shadowAnim.toValue = toShadow
        shadowAnim.duration = exp ? 0.28 : 0.16

        CATransaction.begin()
        CATransaction.setCompletionBlock { completion() }
        shapeLayer.path = toPath
        shapeLayer.strokeColor = toStroke
        shapeLayer.shadowOpacity = toShadow
        shapeLayer.add(pathSpring, forKey: "oxil_path_morph")
        shapeLayer.add(shadowAnim, forKey: "oxil_shadow_morph")
        CATransaction.commit()

        // 2. Top-center anchored content bloom (scale 0.88 -> 1.0 + smooth opacity)
        if let el = expandedContainer.layer {
            let eb = expandedContainer.bounds
            let cx = eb.midX
            let topY = eb.maxY
            var collapsedT = CATransform3DIdentity
            collapsedT = CATransform3DTranslate(collapsedT, cx, topY, 0)
            collapsedT = CATransform3DScale(collapsedT, 0.88, 0.88, 1)
            collapsedT = CATransform3DTranslate(collapsedT, -cx, -topY + 6, 0)

            let curT = el.presentation()?.transform ?? (exp ? collapsedT : CATransform3DIdentity)
            let targetT = exp ? CATransform3DIdentity : collapsedT

            let tSpring = CASpringAnimation(keyPath: "transform")
            tSpring.fromValue = NSValue(caTransform3D: curT)
            tSpring.toValue = NSValue(caTransform3D: targetT)
            tSpring.mass = 1.0
            tSpring.stiffness = exp ? 224.0 : 305.0
            tSpring.damping = exp ? 25.0 : 35.0
            tSpring.duration = tSpring.settlingDuration

            let oAnim = CABasicAnimation(keyPath: "opacity")
            oAnim.fromValue = el.presentation()?.opacity ?? (exp ? 0.0 : 1.0)
            oAnim.toValue = exp ? 1.0 : 0.0
            oAnim.duration = exp ? 0.24 : 0.12
            oAnim.timingFunction = CAMediaTimingFunction(controlPoints: 0.23, 1.0, 0.32, 1.0)
            if exp { oAnim.beginTime = CACurrentMediaTime() + 0.03; oAnim.fillMode = .backwards }

            CATransaction.begin()
            CATransaction.setDisableActions(true)
            el.transform = targetT
            el.opacity = exp ? 1.0 : 0.0
            CATransaction.commit()
            el.add(tSpring, forKey: "oxil_exp_transform")
            el.add(oAnim, forKey: "oxil_exp_opacity")
        }

        // 3. Closed wings crossfade
        if let cl = closedContainer.layer {
            let cAnim = CABasicAnimation(keyPath: "opacity")
            cAnim.fromValue = cl.presentation()?.opacity ?? (exp ? 1.0 : 0.0)
            cAnim.toValue = exp ? 0.0 : 1.0
            cAnim.duration = exp ? 0.10 : 0.18
            if !exp { cAnim.beginTime = CACurrentMediaTime() + 0.08; cAnim.fillMode = .backwards }
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            cl.opacity = exp ? 0.0 : 1.0
            CATransaction.commit()
            cl.add(cAnim, forKey: "oxil_closed_opacity")
        }
    }

    override func layout() {
        super.layout()
        let b = bounds
        let closedR = pillRect(expanded: false)
        let expR = pillRect(expanded: true)

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        shapeLayer.frame = b
        if shapeLayer.animation(forKey: "oxil_path_morph") == nil {
            shapeLayer.path = pathFor(expanded: isExpanded)
            shapeLayer.strokeColor = NSColor.clear.cgColor
            shapeLayer.shadowOpacity = isExpanded ? 0.36 : 0.0
        }
        let activeR = isExpanded ? expR : closedR
        let seamInset: CGFloat = isExpanded ? 19 : 6
        topSeamLayer.isHidden = false
        topSeamLayer.frame = CGRect(
            x: activeR.minX + seamInset,
            y: activeR.maxY - 1,
            width: max(0, activeR.width - seamInset * 2),
            height: 1
        )
        CATransaction.commit()

        // Closed wings positioned inside `closedR` (compact brand-only wings: [O+X] Qwen | 30.5G)
        let earPad: CGFloat = 6
        let topH = closedR.height
        closedContainer.frame = closedR
        let centerGap = hasHardwareNotch ? max(160, hardwareNotchWidth) : 8
        let sideW = max(20, (closedR.width - centerGap) / 2 - earPad)
        let midY = topH / 2
        let leftH = max(13, leftModelLbl.intrinsicContentSize.height)
        let rightH = max(13, rightMetricLbl.intrinsicContentSize.height)
        monogramView.frame = CGRect(x: earPad + 10, y: round(midY - 5.5), width: 11, height: 11)
        leftModelLbl.frame = CGRect(
            x: earPad + 26, y: round(midY - leftH / 2), width: max(10, sideW - 28), height: leftH
        )

        let rightX = closedR.width / 2 + centerGap / 2
        let badgeW: CGFloat = batchBadge.isHidden ? 0 : 21
        if !batchBadge.isHidden {
            let bh = max(13, batchBadge.intrinsicContentSize.height + 1)
            batchBadge.frame = CGRect(x: rightX + 2, y: round(midY - bh / 2), width: badgeW, height: bh)
        }
        rightMetricLbl.frame = CGRect(
            x: rightX + badgeW + (badgeW > 0 ? 3 : 2),
            y: round(midY - rightH / 2),
            width: max(10, sideW - badgeW - 12),
            height: rightH
        )
        prefillLipTrack.frame = CGRect(
            x: closedR.minX + earPad + 14,
            y: closedR.minY + 1.5,
            width: max(0, closedR.width - (earPad + 14) * 2),
            height: 1.5
        )

        // Expanded architectural layout inside `expR`:
        // Top header lives inside the left/right ears (flanking camera on MacBook, clean top bar on external).
        let earWall: CGFloat = 19
        let padX: CGFloat = earWall + 15
        expandedContainer.frame = expR
        let ew = expR.width
        let eh = expR.height
        let innerW = max(10, ew - padX * 2)

        let topBarH: CGFloat = max(28, hardwareNotchHeight)
        let headerMidY = eh - topBarH / 2
        lockupView.frame = CGRect(x: padX, y: round(headerMidY - 6.5), width: 64, height: 13)
        let stateSize = expStateLbl.intrinsicContentSize
        let stateW = min(100, max(36, ceil(stateSize.width) + 2))
        let stateH = max(12, stateSize.height)
        expStateLbl.frame = CGRect(
            x: ew - padX - stateW,
            y: round(headerMidY - stateH / 2),
            width: stateW,
            height: stateH
        )
        expDot.frame = CGRect(x: ew - padX - stateW - 11, y: round(headerMidY - 3), width: 6, height: 6)

        // Model name + runtime meta row directly beneath the physical camera bezel
        var y = eh - topBarH - 16
        let metaSize = expMetaLbl.intrinsicContentSize
        let metaW = min(155, max(56, ceil(metaSize.width) + 2))
        let metaH = max(12, metaSize.height)
        expMetaLbl.frame = CGRect(x: ew - padX - metaW, y: y - 1, width: metaW, height: metaH)
        expModelLbl.frame = CGRect(x: padX, y: y - 1, width: max(60, innerW - metaW - 10), height: 14)

        // Top drafting rule
        y -= 6
        ruleTop.frame = CGRect(x: padX, y: y, width: innerW, height: 0.75)

        // 4 open metric columns with hairline dividers
        y -= 47
        let colW = innerW / 4
        let tiles = [tileDecode, tilePrefill, tileTtft, tileKv]
        for (i, t) in tiles.enumerated() {
            t.frame = CGRect(x: padX + CGFloat(i) * colW, y: y, width: colW, height: 44)
            if i < 3 {
                vRules[i].frame = CGRect(x: padX + CGFloat(i + 1) * colW, y: y + 4, width: 0.75, height: 36)
            }
        }

        // Bottom drafting rule
        y -= 6
        ruleBottom.frame = CGRect(x: padX, y: y, width: innerW, height: 0.75)

        // Sparkline (left) + RAM/Swap (right) aligned on exact shared baseline
        y -= 39
        let leftW = innerW * 0.43
        let rightW = innerW - leftW - 14
        let rightStart = padX + leftW + 14
        sparklineView.frame = CGRect(x: padX, y: y, width: leftW, height: 33)

        ramTitleLbl.frame = CGRect(x: rightStart, y: y + 22, width: 40, height: 11)
        ramValueLbl.frame = CGRect(x: rightStart + 36, y: y + 21, width: rightW - 36, height: 13)
        ramTrack.frame = CGRect(x: rightStart, y: y + 12, width: rightW, height: 3)
        swapLbl.frame = CGRect(x: rightStart, y: y, width: rightW * 0.58, height: 12)
        thermalLbl.frame = CGRect(x: rightStart + rightW * 0.56, y: y, width: rightW * 0.44, height: 12)

        // Minimal editorial footer (generously inset from 24pt curved bottom corners)
        let footerY: CGFloat = 12
        let btnH: CGFloat = 21
        btnActiveOnly.frame = CGRect(x: padX, y: footerY, width: 64, height: btnH)
        btnPin.frame = CGRect(x: padX + 69, y: footerY, width: 46, height: btnH)
        btnLogs.frame = CGRect(x: ew - padX - 154, y: footerY, width: 44, height: btnH)
        btnRestart.frame = CGRect(x: ew - padX - 105, y: footerY, width: 56, height: btnH)
        btnQuit.frame = CGRect(x: ew - padX - 44, y: footerY, width: 44, height: btnH)
    }

    private func updatePulse(active: Bool) {
        if active && !dotPulsing && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            dotPulsing = true
            let anim = CABasicAnimation(keyPath: "opacity")
            anim.fromValue = 1.0
            anim.toValue = 0.30
            anim.duration = 0.72
            anim.autoreverses = true
            anim.repeatCount = .infinity
            monogramView.markLayer.add(anim, forKey: "oxil_pulse")
            expDot.add(anim, forKey: "oxil_pulse")
        } else if !active && dotPulsing {
            dotPulsing = false
            monogramView.markLayer.removeAnimation(forKey: "oxil_pulse")
            expDot.removeAnimation(forKey: "oxil_pulse")
        }
    }

    static func notchPath(in r: CGRect, earRadius e: CGFloat, bottomRadius br: CGFloat, floatingPill: Bool) -> CGPath {
        if floatingPill {
            return CGPath(roundedRect: r.insetBy(dx: 1, dy: 1), cornerWidth: br, cornerHeight: br, transform: nil)
        }
        let p = CGMutablePath()
        let x0 = r.minX
        let y0 = r.minY
        let x1 = r.maxX
        let y1 = r.maxY
        let w = r.width
        let h = r.height
        let b = min(br, (w - e * 2) / 2, max(2, h - e))
        p.move(to: CGPoint(x: x0, y: y1))
        p.addQuadCurve(to: CGPoint(x: x0 + e, y: y1 - e), control: CGPoint(x: x0 + e, y: y1))
        p.addLine(to: CGPoint(x: x0 + e, y: y0 + b))
        p.addQuadCurve(to: CGPoint(x: x0 + e + b, y: y0), control: CGPoint(x: x0 + e, y: y0))
        p.addLine(to: CGPoint(x: x1 - e - b, y: y0))
        p.addQuadCurve(to: CGPoint(x: x1 - e, y: y0 + b), control: CGPoint(x: x1 - e, y: y0))
        p.addLine(to: CGPoint(x: x1 - e, y: y1 - e))
        p.addQuadCurve(to: CGPoint(x: x1, y: y1), control: CGPoint(x: x1 - e, y: y1))
        p.closeSubpath()
        return p
    }

    private static func fmtTok(_ n: Int) -> String {
        if n >= 1000 { return String(format: "%.1fK", Double(n) / 1000.0) }
        return "\(n)"
    }

    private static func prettyCacheMode(_ raw: String?) -> String {
        switch raw {
        case "hot_live": return "HotLive"
        case "hot_rewind": return "Rewind"
        case "stitch": return "HyPiC"
        case "parked_side": return "Parked"
        case "cold": return "Cold"
        default: return "last"
        }
    }
}
