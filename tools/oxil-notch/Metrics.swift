import Foundation

struct HealthDiagPayload: Decodable {
    let apple_family: UInt32?
    let gpu_cores: UInt32?
    let working_set_bytes: UInt64?
    let weight_residency_bytes: UInt64?
    let prefill_backend: String?
    let thermal_state: String?
    let low_power_mode: Bool?
    let spec_mean_accept_len: Double?
    let last_prompt_cache_reuse: Double?
    let live_decode_tok_s: Double?
    let last_decode_tok_s: Double?
    let last_ttft_ms: Double?
    let last_prefill_tok_s: Double?
    let last_cache_mode: String?
    let last_prompt_tokens: Int?
}

struct HealthPayload: Decodable {
    let status: String?
    let version: String?
    let loaded_model: String?
    let architecture: String?
    let model_format: String?
    let decode_backend: String?
    let nax_active: Bool?
    let kv_mode: String?
    let dflash_loaded: Bool?
    let mtp_loaded: Bool?
    let vision_loaded: Bool?
    let vision_resident: Bool?
    let phys_footprint_bytes: UInt64?
    let mapped_weight_bytes: UInt64?
    let gpu_active_bytes: UInt64?
    let kv_cache_bytes: UInt64?
    let active_requests: Int?
    let queued_requests: Int?
    let max_batch_size: Int?
    let prefill_tokens_done: Int?
    let prefill_tokens_total: Int?
    let memory_pressure: String?
    let gpu_wait_stalled: Bool?
    let gpu_stalls_total: UInt64?
    let diag: HealthDiagPayload?
}

struct TelemetryRowFallback: Decodable {
    let cache_mode: String?
    let prompt_tokens: Int?
    let recomputed_tokens: Int?
    let ttft_ms: Double?
    let prefill_ms: Double?
    let decode_tok_s: Double?
    let spec_al: Double?
}

enum NotchActivityState: Equatable {
    case offline
    case idle
    case prefilling
    case decoding
    case alert
}

struct NotchSnapshot {
    var online: Bool = false
    var version: String = ""
    var modelName: String = "No server"
    var shortModel: String = "OXIL"
    var modelFormat: String = ""
    var backendLabel: String = "Metal 4"
    var naxActive: Bool = false
    var kvMode: String = ""
    var dflashLoaded: Bool = false
    var mtpLoaded: Bool = false
    var visionLoaded: Bool = false
    var visionResident: Bool = false

    var residentGB: Double = 0
    var totalRamGB: Double = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    var swapUsedMB: Double = 0
    var swapDeltaMB: Double = 0
    var kvCacheMiB: Double = 0
    var memoryPressure: String = "ok"
    var thermalState: String = "nominal"
    var gpuStalled: Bool = false
    var gpuStallsTotal: UInt64 = 0

    var activeRequests: Int = 0
    var queuedRequests: Int = 0
    var prefillDone: Int = 0
    var prefillTotal: Int = 0

    var liveDecodeTokS: Double? = nil
    var lastDecodeTokS: Double? = nil
    var lastTtftMs: Double? = nil
    var lastPrefillTokS: Double? = nil
    var lastCacheMode: String? = nil
    var lastPromptTokens: Int = 0
    var specAcceptLen: Double? = nil
    var sparkline: [Double] = []

    var prefillRatio: Double? {
        guard prefillTotal > 0 else { return nil }
        return min(1.0, max(0.0, Double(prefillDone) / Double(prefillTotal)))
    }

    var displayDecodeTokS: Double? {
        liveDecodeTokS ?? lastDecodeTokS
    }

    var activity: NotchActivityState {
        if !online { return .offline }
        if gpuStalled || memoryPressure == "hard" || memoryPressure == "critical" { return .alert }
        if prefillTotal > 0 && prefillDone < prefillTotal { return .prefilling }
        if activeRequests > 0 {
            return (liveDecodeTokS != nil) ? .decoding : .prefilling
        }
        return .idle
    }
}

final class MetricsPoller {
    let host: String
    let port: Int
    let demoMode: Bool
    var onUpdate: ((NotchSnapshot) -> Void)?

    private let session: URLSession
    private var timer: DispatchSourceTimer?
    private var sparkline: [Double] = []
    private var lastTelemetrySize: UInt64 = 0
    private var cachedTelemetry: TelemetryRowFallback?
    private var baselineSwapMB: Double = MetricsPoller.readSwapUsedMB()
    private var demoTick: Int = 0
    private var lastInterval: Double = 1.0

    init(host: String, port: Int, demoMode: Bool) {
        self.host = host
        self.port = port
        self.demoMode = demoMode
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 0.8
        cfg.timeoutIntervalForResource = 1.0
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        self.session = URLSession(configuration: cfg)
    }

    func start() {
        schedule(interval: demoMode ? 0.45 : 0.6)
        tick()
    }

    func stop() {
        timer?.cancel()
        timer = nil
    }

    private func schedule(interval: Double) {
        if timer != nil && abs(interval - lastInterval) < 0.05 { return }
        lastInterval = interval
        timer?.cancel()
        let t = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
        t.schedule(deadline: .now() + interval, repeating: interval, leeway: .milliseconds(40))
        t.setEventHandler { [weak self] in self?.tick() }
        t.resume()
        timer = t
    }

    private func tick() {
        if demoMode {
            let snap = makeDemoSnapshot()
            DispatchQueue.main.async { [weak self] in self?.onUpdate?(snap) }
            return
        }
        guard let url = URL(string: "http://\(host):\(port)/health") else { return }
        let task = session.dataTask(with: url) { [weak self] data, resp, err in
            guard let self else { return }
            let swapMB = Self.readSwapUsedMB()
            guard err == nil,
                  let http = resp as? HTTPURLResponse, http.statusCode == 200,
                  let data,
                  let payload = try? JSONDecoder().decode(HealthPayload.self, from: data) else {
                var snap = NotchSnapshot()
                snap.online = false
                snap.swapUsedMB = swapMB
                snap.sparkline = self.sparkline
                self.schedule(interval: 2.0)
                DispatchQueue.main.async { self.onUpdate?(snap) }
                return
            }
            let snap = self.buildSnapshot(from: payload, swapMB: swapMB)
            let nextInterval: Double = (snap.activeRequests > 0 || snap.prefillTotal > 0) ? 0.25 : 1.1
            self.schedule(interval: nextInterval)
            DispatchQueue.main.async { self.onUpdate?(snap) }
        }
        task.resume()
    }

    private func buildSnapshot(from p: HealthPayload, swapMB: Double) -> NotchSnapshot {
        var s = NotchSnapshot()
        s.online = true
        s.version = p.version ?? ""
        s.modelName = p.loaded_model ?? "Idle"
        s.shortModel = Self.shortenModel(s.modelName)
        s.modelFormat = (p.model_format ?? "").uppercased()
        s.naxActive = p.nax_active ?? false
        let rawBe = p.decode_backend ?? "direct-metal4"
        if rawBe.contains("nax") { s.backendLabel = "Metal 4 NAX" }
        else if rawBe.contains("metal4") { s.backendLabel = "Metal 4" }
        else if rawBe.contains("metal3") { s.backendLabel = "Metal 3" }
        else { s.backendLabel = rawBe }
        s.kvMode = (p.kv_mode ?? "").uppercased()
        s.dflashLoaded = p.dflash_loaded ?? false
        s.mtpLoaded = p.mtp_loaded ?? false
        s.visionLoaded = p.vision_loaded ?? false
        s.visionResident = p.vision_resident ?? false

        let phys = p.phys_footprint_bytes ?? 0
        let mapped = p.mapped_weight_bytes ?? 0
        let weightRes = p.diag?.weight_residency_bytes ?? 0
        let residentBytes = max(phys, max(mapped, weightRes))
        s.residentGB = Double(residentBytes) / 1_073_741_824.0
        s.swapUsedMB = swapMB
        if swapMB < baselineSwapMB { baselineSwapMB = swapMB }
        s.swapDeltaMB = max(0.0, swapMB - baselineSwapMB)
        s.kvCacheMiB = Double(p.kv_cache_bytes ?? 0) / 1_048_576.0
        s.memoryPressure = p.memory_pressure ?? "ok"
        s.thermalState = p.diag?.thermal_state ?? "nominal"
        s.gpuStalled = p.gpu_wait_stalled ?? false
        s.gpuStallsTotal = p.gpu_stalls_total ?? 0

        s.activeRequests = p.active_requests ?? 0
        s.queuedRequests = p.queued_requests ?? 0
        s.prefillDone = p.prefill_tokens_done ?? 0
        s.prefillTotal = p.prefill_tokens_total ?? 0

        s.liveDecodeTokS = p.diag?.live_decode_tok_s
        s.lastDecodeTokS = p.diag?.last_decode_tok_s
        s.lastTtftMs = p.diag?.last_ttft_ms
        s.lastPrefillTokS = p.diag?.last_prefill_tok_s
        s.lastCacheMode = p.diag?.last_cache_mode
        s.lastPromptTokens = p.diag?.last_prompt_tokens ?? 0
        s.specAcceptLen = p.diag?.spec_mean_accept_len

        // Fallback to local telemetry.jsonl if connected to an older server without live diag fields.
        if s.lastTtftMs == nil || s.lastDecodeTokS == nil {
            if let row = readLastTelemetryRow() {
                if s.lastDecodeTokS == nil { s.lastDecodeTokS = row.decode_tok_s }
                if s.lastTtftMs == nil { s.lastTtftMs = row.ttft_ms ?? row.prefill_ms }
                if s.lastCacheMode == nil { s.lastCacheMode = row.cache_mode }
                if s.lastPromptTokens == 0 { s.lastPromptTokens = row.prompt_tokens ?? 0 }
                if s.specAcceptLen == nil { s.specAcceptLen = row.spec_al }
                if s.lastPrefillTokS == nil, let recomp = row.recomputed_tokens, recomp >= 32,
                   let ms = (row.prefill_ms ?? row.ttft_ms), ms > 0 {
                    s.lastPrefillTokS = Double(recomp) * 1000.0 / ms
                }
            }
        }

        if let live = s.liveDecodeTokS, live > 0 {
            sparkline.append(live)
            if sparkline.count > 28 { sparkline.removeFirst(sparkline.count - 28) }
        } else if sparkline.isEmpty, let last = s.lastDecodeTokS, last > 0 {
            sparkline = [last]
        }
        s.sparkline = sparkline
        return s
    }

    private func readLastTelemetryRow() -> TelemetryRowFallback? {
        let path = (NSHomeDirectory() as NSString).appendingPathComponent(".cache/oxil-hypic/telemetry.jsonl")
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
              let sz = attrs[.size] as? UInt64, sz > 0 else { return nil }
        if sz == lastTelemetrySize { return cachedTelemetry }
        guard let fh = FileHandle(forReadingAtPath: path) else { return nil }
        defer { try? fh.close() }
        let readLen = min(sz, 4096)
        try? fh.seek(toOffset: sz - readLen)
        guard let chunk = try? fh.read(upToCount: Int(readLen)),
              let text = String(data: chunk, encoding: .utf8) else { return nil }
        let lastLine = text.split(separator: "\n").last.map(String.init) ?? ""
        if let d = lastLine.data(using: .utf8),
           let row = try? JSONDecoder().decode(TelemetryRowFallback.self, from: d) {
            lastTelemetrySize = sz
            cachedTelemetry = row
            return row
        }
        return cachedTelemetry
    }

    static func readSwapUsedMB() -> Double {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        let rc = sysctlbyname("vm.swapusage", &usage, &size, nil, 0)
        guard rc == 0 else { return 0 }
        return Double(usage.xsu_used) / 1_048_576.0
    }

    static func shortenModel(_ name: String) -> String {
        let low = name.lowercased()
        if low.contains("nemochonk") || low.contains("mistral") { return "Mistral" }
        if low.contains("qwen") { return "Qwen" }
        if low.contains("glimmer") || low.contains("puli") { return "Glimmer" }
        if low.contains("gemma") { return "Gemma" }
        if low.contains("llama") { return "Llama" }
        if low.contains("deepseek") { return "DeepSeek" }
        if low.contains("phi") { return "Phi" }
        let brand = name
            .split(whereSeparator: { $0 == "-" || $0 == "_" || $0 == " " })
            .first
            .map(String.init) ?? name
        if brand.count <= 9 { return brand }
        return String(brand.prefix(8)) + "…"
    }

    private func makeDemoSnapshot() -> NotchSnapshot {
        demoTick += 1
        let phase = (demoTick / 12) % 3
        var s = NotchSnapshot()
        s.online = true
        s.version = "0.3.5"
        s.modelName = "Swift-Qwen4-35B-A3B-MLX-6bit"
        s.shortModel = "Qwen"
        s.modelFormat = "MLX"
        s.backendLabel = "Metal 4"
        s.kvMode = "TQ4"
        s.dflashLoaded = true
        s.residentGB = 42.1
        s.swapUsedMB = Self.readSwapUsedMB()
        s.kvCacheMiB = 218.4
        s.lastPrefillTokS = 355.0
        s.lastTtftMs = 272.7
        s.lastCacheMode = "hot_live"
        s.lastPromptTokens = 15840
        s.specAcceptLen = 2.89
        if phase == 0 {
            s.activeRequests = 1
            s.prefillTotal = 15840
            s.prefillDone = min(15840, (demoTick % 12 + 1) * 1320)
        } else if phase == 1 {
            s.activeRequests = 4
            let val = 78.0 + Double((demoTick * 7) % 11) * 0.9
            s.liveDecodeTokS = val
            s.lastDecodeTokS = val
            sparkline.append(val)
            if sparkline.count > 28 { sparkline.removeFirst(sparkline.count - 28) }
        } else {
            s.activeRequests = 0
            s.lastDecodeTokS = 56.2
        }
        s.sparkline = sparkline
        return s
    }
}
