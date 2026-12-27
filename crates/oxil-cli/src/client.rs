//! Minimal zero-dependency HTTP/1.1 client for probing a local `oxil-server`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde::Deserialize;

/// Subset of `GET /health` consumed by `oxil status`, `doctor`, `bench`, and `launch`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct HealthInfo {
    /// Absent on older servers and architectures without Splash.
    pub splash_m1: Option<SplashStatus>,
    /// Running `oxil-server` package version string (for CLI/server drift checks).
    #[serde(default)]
    pub version: Option<String>,
    /// Underlying `libmlx` version string.
    #[serde(default)]
    pub mlx_version: Option<String>,
    /// Loaded model identifier, if inference engine is active.
    pub loaded_model: Option<String>,
    /// Model architecture tag (e.g. `"mistral5_nemochonk"` or omitted for Qwen4).
    #[serde(default)]
    pub architecture: Option<String>,
    /// Checkpoint storage/quantization format (`"gguf"`, `"fitq"`, `"mlx"`, `"native"`).
    #[serde(default)]
    pub model_format: Option<String>,
    /// Whether bundled `Lightning MTP` is loaded.
    #[serde(default)]
    pub mtp_loaded: bool,
    /// Whether `DFlash2` block-diffusion drafter is loaded.
    #[serde(default)]
    pub dflash_loaded: bool,
    /// Whether native `Qwen4VisionTower` capability is enabled (eager or lazy).
    #[serde(default)]
    pub vision_loaded: bool,
    /// Resolved `Qwen4VisionTower` residency policy (`"eager"`, `"lazy"`, or `"off"`).
    #[serde(default)]
    pub vision_mode: Option<String>,
    /// Whether `Qwen4VisionTower` BF16 weights (`~893 MB`) are currently resident in GPU RAM.
    #[serde(default)]
    pub vision_resident: Option<bool>,
    /// Active KV quantization mode (`"tq4"` or `"bf16"`).
    pub kv_mode: Option<String>,
    /// Active PLE n-gram table backing (`"ram"` or `"mmap"`).
    #[serde(default)]
    pub ple_offload: Option<String>,
    /// Active decode execution backend (`"direct-metal4-nax"`, `"direct-metal3"`, or `"libmlx"`).
    #[serde(default)]
    pub decode_backend: Option<String>,
    /// Native context window of the active loaded model.
    pub max_context_tokens: Option<usize>,
    /// Current Darwin `phys_footprint` in bytes.
    #[serde(default)]
    pub phys_footprint_bytes: u64,
    /// Active Metal GPU memory in bytes.
    #[serde(default)]
    pub gpu_active_bytes: u64,
    /// Cumulative process disk read bytes (`ri_diskio_bytesread`) when exposed by `/health`.
    #[serde(default)]
    pub disk_read_bytes: u64,
    /// Memory-mapped weight shard bytes when exposed by `/health`.
    #[serde(default)]
    pub mapped_weight_bytes: u64,
    /// Live KV cache footprint in bytes when exposed by `/health`.
    #[serde(default)]
    pub kv_cache_bytes: u64,
    /// Current memory pressure label (`"Normal"`, `"Warn"`, `"Critical"`).
    #[serde(default)]
    pub memory_pressure: Option<String>,
    /// Optional additive performance flight recorder (`GET /health` -> `"diag"`).
    #[serde(default)]
    pub diag: Option<HealthDiag>,
    /// Metal 4 GPU waits that crossed the 30 s warning threshold since process start (`PR #71`).
    #[serde(default)]
    pub gpu_stalls_total: u64,
}

/// Additive performance flight-recorder payload returned by `oxil-server` `>= 0.2.10`.
#[derive(Debug, Clone, Default, Deserialize)]
#[allow(clippy::struct_excessive_bools, dead_code)]
pub struct HealthDiag {
    /// Apple GPU family (`7`..`10`).
    #[serde(default)]
    pub apple_family: u32,
    /// GPU core count.
    #[serde(default)]
    pub gpu_cores: u32,
    /// Effective working set in bytes.
    #[serde(default)]
    pub working_set_bytes: u64,
    /// Hardware working set in bytes.
    #[serde(default)]
    pub hw_working_set_bytes: u64,
    /// Static weight bytes registered in `MTLResidencySet`s.
    #[serde(default)]
    pub weight_residency_bytes: u64,
    /// Hard residency ceiling in bytes.
    #[serde(default)]
    pub max_residency_bytes: u64,
    /// Whether weight residency hit its ceiling.
    #[serde(default)]
    pub residency_capped: bool,
    /// Whether wired `requestResidency` is currently active.
    #[serde(default)]
    pub residency_pinned: bool,
    /// Active zero-copy mmap alignment (`8` or `16`).
    #[serde(default)]
    pub min_nocopy_align: Option<u32>,
    /// Metal 4 -> Metal 3 fallback reason (`"none"` when on Metal 4).
    #[serde(default)]
    pub metal4_fallback_reason: String,
    /// Active prefill backend (`"libmlx"`, `"direct-metal4"`, etc.).
    #[serde(default)]
    pub prefill_backend: String,
    /// Whether `MTL4CommitOptions` feedback handler is enabled.
    #[serde(default)]
    pub m4_feedback_enabled: bool,
    /// macOS thermal state (`"nominal"`, `"fair"`, `"serious"`, `"critical"`).
    #[serde(default)]
    pub thermal_state: String,
    /// Whether macOS Low Power Mode is enabled.
    #[serde(default)]
    pub low_power_mode: bool,
    /// Completed Metal command buffers since startup.
    #[serde(default)]
    pub cb_commits: u64,
    /// Subset of completed CBs with valid GPU timestamps.
    #[serde(default)]
    pub cb_gpu_timed_commits: u64,
    /// Mean wall wait per CB (`ms`).
    #[serde(default)]
    pub cb_mean_wait_ms: f64,
    /// Mean GPU execution per CB (`ms`).
    #[serde(default)]
    pub cb_mean_gpu_ms: f64,
    /// Estimated Metal commit/driver overhead per CB (`ms`).
    #[serde(default)]
    pub cb_overhead_ms: f64,
    /// Peak observed CB wait (`ms`).
    #[serde(default)]
    pub cb_max_wait_ms: f64,
    /// Last speculative mean acceptance length (`DFlash2` / `MTP`).
    #[serde(default)]
    pub spec_mean_accept_len: Option<f64>,
    /// Last request KV prefix cache reuse ratio (`0.0..=1.0`).
    #[serde(default)]
    pub last_prompt_cache_reuse: Option<f64>,
    /// Active `OXIL_*` environment variable names.
    #[serde(default)]
    pub active_oxil_envs: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SplashStatus {
    status: String,
    ane_channels: u32,
    hybrid_layers: u64,
}

impl SplashStatus {
    pub fn summary(&self) -> String {
        match self.status.as_str() {
            "active" if self.ane_channels > 0 => format!(
                "Splash M1: active ({} ANE channels, {} hybrid layers since startup)",
                self.ane_channels, self.hybrid_layers
            ),
            "fallback" => format!(
                "WARNING: Splash M1 fell back to GPU ({} hybrid layers since startup). Check `oxil logs`.",
                self.hybrid_layers
            ),
            "off" => "Splash M1: off".into(),
            _ => "Splash M1: unknown".into(),
        }
    }
}

impl HealthInfo {
    pub fn report_splash(&self) {
        if let Some(splash) = &self.splash_m1 {
            eprintln!("{}", splash.summary());
        }
    }

    pub fn report_splash_usage(&self, after: Option<&Self>) {
        let Some(start) = &self.splash_m1 else { return };
        if start.status != "active" {
            return;
        }
        let Some(end) = after.and_then(|h| h.splash_m1.as_ref()) else {
            eprintln!("Splash M1: final status unavailable");
            return;
        };
        if end.status != start.status {
            eprintln!("{}", end.summary());
        }
        eprintln!(
            "Splash M1: {} hybrid FFN layers during benchmark",
            end.hybrid_layers.saturating_sub(start.hybrid_layers)
        );
    }

    /// Returns `true` when the live server is serving a Mistral 5 (`NemoChonk`) checkpoint.
    #[must_use]
    pub fn is_mistral5(&self) -> bool {
        self.architecture
            .as_deref()
            .is_some_and(|a| a.to_ascii_lowercase().contains("mistral5"))
    }

    /// Returns `true` when the live server is serving a Universal Direct Metal 4 model
    /// (e.g. `muse_glimmer`, `llama`, `qwen3`, `gemma3`).
    #[must_use]
    pub fn is_universal(&self) -> bool {
        self.architecture.as_deref().is_some_and(|a| {
            let l = a.to_ascii_lowercase();
            if l.contains("mistral5") || l.contains("nemochonk") {
                return false;
            }
            l.contains("muse_glimmer")
                || l.contains("universal")
                || l.contains("glimmer")
                || l.contains("llama")
                || l.contains("qwen3")
                || l.contains("qwen2")
                || l.contains("mistral")
                || l.contains("gemma")
        })
    }

    /// Returns `true` when the live server is serving Meta Muse Glimmer (`1.0` or `1.5`).
    #[must_use]
    pub fn is_glimmer(&self) -> bool {
        self.architecture
            .as_deref()
            .is_some_and(|a| a.to_ascii_lowercase().contains("glimmer"))
    }
}

/// Single model entry returned by `GET /v1/models`.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelEntry {
    /// Model identifier.
    pub id: String,
    /// Supported context window in tokens (defaults to `1_048_576` for older servers).
    #[serde(default = "default_context_length")]
    pub context_length: usize,
}

#[derive(Debug, Deserialize)]
struct ModelsEnvelope {
    data: Vec<ModelEntry>,
}

const fn default_context_length() -> usize {
    1_048_576
}

/// Resolved endpoint metadata of a live `oxil-server`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerEndpoint {
    /// Base URL without trailing slash (e.g., `http://127.0.0.1:8080`).
    pub base_url: String,
    /// Active loaded model identifier.
    pub model_id: String,
    /// Active context window in tokens.
    pub context_length: usize,
    /// Whether image/video vision inputs are enabled.
    pub vision_loaded: bool,
}

/// Queries `GET /health` on `host:port`.
pub fn get_health(host: &str, port: u16) -> Result<HealthInfo, String> {
    let body = http_get_json(host, port, "/health", Duration::from_secs(2))?;
    serde_json::from_str(&body).map_err(|e| format!("invalid /health JSON: {e}"))
}

/// Queries `GET /v1/models` on `host:port`.
pub fn get_models(host: &str, port: u16) -> Result<Vec<ModelEntry>, String> {
    let body = http_get_json(host, port, "/v1/models", Duration::from_secs(2))?;
    let env: ModelsEnvelope =
        serde_json::from_str(&body).map_err(|e| format!("invalid /v1/models JSON: {e}"))?;
    Ok(env.data)
}

/// Resolves the live server endpoint, loaded model ID, context length, and vision capability.
pub fn resolve_endpoint(host: &str, port: u16) -> Result<ServerEndpoint, String> {
    let health = get_health(host, port)?;
    let models = get_models(host, port).unwrap_or_default();
    let model_id = health
        .loaded_model
        .or_else(|| models.first().map(|m| m.id.clone()))
        .ok_or_else(|| "oxil-server is running without a loaded model".to_owned())?;
    let context_length = health
        .max_context_tokens
        .or_else(|| models.first().map(|m| m.context_length))
        .filter(|&n| n > 0)
        .unwrap_or(default_context_length());
    Ok(ServerEndpoint {
        base_url: format!("http://{host}:{port}"),
        model_id,
        context_length,
        vision_loaded: health.vision_loaded,
    })
}

fn http_get_json(host: &str, port: u16, path: &str, timeout: Duration) -> Result<String, String> {
    let addr = resolve_addr(host, port)?;
    let mut stream =
        TcpStream::connect_timeout(&addr, timeout).map_err(|e| format!("connect failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write failed: {e}"))?;

    let mut raw = Vec::with_capacity(1024);
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read failed: {e}"))?;
    parse_http_body(&raw)
}

pub(crate) fn resolve_addr(host: &str, port: u16) -> Result<SocketAddr, String> {
    let target = if host == "0.0.0.0" {
        "127.0.0.1"
    } else if host == "::" {
        "::1"
    } else {
        host
    };
    (target, port)
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve {target}:{port}: {e}"))?
        .next()
        .ok_or_else(|| format!("no address resolved for {target}:{port}"))
}

fn parse_http_body(raw: &[u8]) -> Result<String, String> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_owned())?;
    let headers = std::str::from_utf8(&raw[..sep]).map_err(|e| format!("invalid headers: {e}"))?;
    let status_line = headers.lines().next().unwrap_or_default();
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&code) {
        return Err(format!("HTTP {code} ({status_line})"));
    }
    let body_bytes = &raw[sep + 4..];
    let is_chunked = headers.lines().any(|l| {
        l.to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
    });
    if is_chunked {
        decode_chunked(body_bytes)
    } else {
        String::from_utf8(body_bytes.to_vec()).map_err(|e| format!("invalid UTF-8 body: {e}"))
    }
}

fn decode_chunked(mut src: &[u8]) -> Result<String, String> {
    let mut out = Vec::new();
    while let Some(crlf) = src.windows(2).position(|w| w == b"\r\n") {
        let len_str = std::str::from_utf8(&src[..crlf])
            .map_err(|e| format!("invalid chunk header: {e}"))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let len = usize::from_str_radix(len_str, 16).map_err(|e| format!("bad chunk size: {e}"))?;
        src = &src[crlf + 2..];
        if len == 0 {
            break;
        }
        if src.len() < len {
            return Err("truncated chunked response".to_owned());
        }
        out.extend_from_slice(&src[..len]);
        src = &src[len..];
        if src.starts_with(b"\r\n") {
            src = &src[2..];
        }
    }
    String::from_utf8(out).map_err(|e| format!("invalid UTF-8 chunked body: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_and_chunked_http_responses() {
        let plain = b"HTTP/1.1 200 OK\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}";
        assert_eq!(parse_http_body(plain).as_deref(), Ok("{\"status\":\"ok\"}"));

        let chunked =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n7\r\n{\"a\":1}\r\n0\r\n\r\n";
        assert_eq!(parse_http_body(chunked).as_deref(), Ok("{\"a\":1}"));

        let err = b"HTTP/1.1 503 Service Unavailable\r\n\r\n";
        assert!(parse_http_body(err).is_err());
    }
}
