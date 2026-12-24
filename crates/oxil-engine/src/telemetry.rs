//! Exhaustive structured per-request telemetry emitted to `tracing` logs and buffered JSONL
//! (`<ssd_cache_dir>/telemetry.jsonl`) with zero private prompt/output content exposure.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use oxil_models::{MtpDecodeStats, ReasoningEffort};
use serde::Serialize;

use crate::hot_prefill::PrefillRun;
use crate::types::{
    ChatInferenceRequest, FinishReason, GenerationEvent, InferenceMetrics, UsageStats,
};

/// Phase timings captured around a single chat inference request.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PhaseTimings {
    pub(crate) queue_wait_ms: f64,
    pub(crate) tokenize_ms: f64,
    pub(crate) ssd_hydrate_ms: f64,
    pub(crate) prefill_ms: f64,
    pub(crate) first_tok_ms: f64,
    pub(crate) ttft_ms: f64,
    pub(crate) materialize_ms: f64,
    pub(crate) decode_secs: f64,
    pub(crate) total_ms: f64,
}

/// Prefill cache and `HotSession` diagnostic summary for telemetry.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CacheSummary {
    pub(crate) prompt_tokens: usize,
    pub(crate) prefix_reused: usize,
    pub(crate) stitched: usize,
    pub(crate) recomputed: usize,
    pub(crate) ssd_hydrated: usize,
    pub(crate) ssd_recorded: usize,
    pub(crate) ssd_total_bytes: u64,
    pub(crate) hot_hit: bool,
    pub(crate) parked_hot: bool,
    pub(crate) hot_rewind_tokens: usize,
    pub(crate) hot_checkpoints: usize,
    pub(crate) cache_mode: &'static str,
    pub(crate) hot_miss_reason: &'static str,
    pub(crate) diverged_at: Option<usize>,
}

impl CacheSummary {
    pub(crate) const fn from_prefill(
        prefill: &PrefillRun,
        prompt_tokens: usize,
        ssd_total_bytes: u64,
        hot_checkpoints: usize,
    ) -> Self {
        Self {
            prompt_tokens,
            prefix_reused: prefill.prefix_reused,
            stitched: prefill.stitched,
            recomputed: prefill.recomputed,
            ssd_hydrated: prefill.ssd_hydrated,
            ssd_recorded: prefill.ssd_recorded,
            ssd_total_bytes,
            hot_hit: prefill.hot_hit,
            parked_hot: prefill.preserve_existing_hot,
            hot_rewind_tokens: prefill.hot_rewind_tokens,
            hot_checkpoints,
            cache_mode: prefill.cache_mode,
            hot_miss_reason: prefill.hot_miss_reason,
            diverged_at: prefill.diverged_at,
        }
    }
}

/// Memory footprint snapshot before and after a single request.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MemorySnapshot {
    pub(crate) phys_before: u64,
    pub(crate) phys_after: u64,
    pub(crate) gpu_active_before: u64,
    pub(crate) gpu_active_after: u64,
    pub(crate) gpu_peak: u64,
    pub(crate) live_kv_bytes: u64,
    pub(crate) live_indexer_bytes: u64,
    pub(crate) hypic_ram_bytes: u64,
}

/// Output token/tool summary (names only, never private prompt or argument contents).
pub(crate) struct OutputSummary<'a> {
    pub(crate) completion_tokens: usize,
    pub(crate) think_chars: usize,
    pub(crate) content_chars: usize,
    pub(crate) tool_calls_out: &'a [String],
    pub(crate) mtp_stats: Option<&'a MtpDecodeStats>,
    pub(crate) constrained_steps: usize,
    pub(crate) finish_reason: &'a FinishReason,
    pub(crate) cancelled: bool,
}

/// Complete per-request diagnostic record written to `telemetry.jsonl`.
#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct RequestTelemetry {
    pub(crate) ts_unix_ms: u64,
    pub(crate) id: u64,
    pub(crate) messages_count: usize,
    pub(crate) tools_in: usize,
    pub(crate) reasoning_effort: &'static str,
    pub(crate) max_tokens: usize,
    pub(crate) temp: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: usize,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) prefix_reused_tokens: usize,
    pub(crate) stitched_tokens: usize,
    pub(crate) recomputed_tokens: usize,
    pub(crate) cache_mode: &'static str,
    pub(crate) hot_hit: bool,
    pub(crate) parked_hot: bool,
    pub(crate) hot_rewind_tokens: usize,
    pub(crate) hot_checkpoints: usize,
    pub(crate) hot_miss_reason: &'static str,
    pub(crate) diverged_at: Option<usize>,
    pub(crate) ssd_hydrated_chunks: usize,
    pub(crate) ssd_recorded_chunks: usize,
    pub(crate) ssd_total_mb: f64,
    pub(crate) queue_wait_ms: f64,
    pub(crate) tokenize_ms: f64,
    pub(crate) ssd_hydrate_ms: f64,
    pub(crate) prefill_ms: f64,
    pub(crate) first_tok_ms: f64,
    pub(crate) ttft_ms: f64,
    pub(crate) materialize_ms: f64,
    pub(crate) decode_ms: f64,
    pub(crate) total_ms: f64,
    pub(crate) completion_tokens: usize,
    pub(crate) think_chars: usize,
    pub(crate) content_chars: usize,
    pub(crate) tool_calls_out: Vec<String>,
    pub(crate) decode_tok_s: f64,
    pub(crate) step_ms: f64,
    pub(crate) mtp_enabled: bool,
    pub(crate) mtp_acceptance_rate: f64,
    pub(crate) spec_al: f64,
    pub(crate) mtp_verify_steps: usize,
    pub(crate) mtp_draft_ms: f64,
    pub(crate) mtp_verify_ms: f64,
    pub(crate) mtp_commit_ms: f64,
    pub(crate) mtp_rollbacks: usize,
    pub(crate) phys_gb_before: f64,
    pub(crate) phys_gb_after: f64,
    pub(crate) gpu_active_gb_before: f64,
    pub(crate) gpu_active_gb_after: f64,
    pub(crate) gpu_peak_gb: f64,
    pub(crate) live_kv_mb: f64,
    pub(crate) live_indexer_mb: f64,
    pub(crate) hypic_ram_mb: f64,
    pub(crate) finish_reason: String,
    pub(crate) cancelled: bool,
}

/// Records buffered before one append to disk.
const FLUSH_ENTRIES: usize = 32;
/// Maximum age of a buffered record at the next append.
const FLUSH_INTERVAL: Duration = Duration::from_secs(60);
/// Size at which `telemetry.jsonl` rotates to a single `.old` file.
const MAX_JSONL_BYTES: u64 = 10 * 1024 * 1024;

/// In-memory JSONL batch, flushed on count, age, or drop to spare the SSD per-request writes.
struct JsonlBuffer {
    path: PathBuf,
    pending: String,
    entries: usize,
    since: Instant,
    max_bytes: u64,
}

impl JsonlBuffer {
    fn new(path: PathBuf, max_bytes: u64) -> Self {
        Self {
            path,
            pending: String::new(),
            entries: 0,
            since: Instant::now(),
            max_bytes,
        }
    }

    fn push(&mut self, line: &str, now: Instant) {
        if self.entries == 0 {
            self.since = now;
        }
        self.pending.push_str(line);
        self.pending.push('\n');
        self.entries += 1;
        if self.entries >= FLUSH_ENTRIES
            || now.saturating_duration_since(self.since) >= FLUSH_INTERVAL
        {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let on_disk = fs::metadata(&self.path).map_or(0, |m| m.len());
        let incoming = u64::try_from(self.pending.len()).unwrap_or(u64::MAX);
        if on_disk > 0 && on_disk.saturating_add(incoming) > self.max_bytes {
            let mut old = self.path.clone().into_os_string();
            old.push(".old");
            let _ = fs::rename(&self.path, old);
        }
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = file.write_all(self.pending.as_bytes());
        }
        // Telemetry is best effort: a failed write drops the batch rather than growing forever.
        self.pending.clear();
        self.entries = 0;
    }
}

impl Drop for JsonlBuffer {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Optional buffered JSONL telemetry writer co-located with the `NVMe` SSD cache directory.
pub(crate) struct TelemetrySink {
    jsonl: Option<Mutex<JsonlBuffer>>,
}

impl TelemetrySink {
    pub(crate) fn new(ssd_cache_dir: Option<&Path>) -> Self {
        let jsonl = ssd_cache_dir.map(|dir| {
            let _ = fs::create_dir_all(dir);
            let path = dir.join("telemetry.jsonl");
            Mutex::new(JsonlBuffer::new(path, MAX_JSONL_BYTES))
        });
        Self { jsonl }
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn record(
        &self,
        req: &ChatInferenceRequest,
        max_tokens: usize,
        cache: CacheSummary,
        timings: PhaseTimings,
        mem: MemorySnapshot,
        out: &OutputSummary<'_>,
    ) {
        let extra_toks = out.completion_tokens.saturating_sub(1);
        let decode_tok_s = if timings.decode_secs > 1e-6 && extra_toks > 0 {
            (extra_toks as f64) / timings.decode_secs
        } else {
            0.0
        };
        let (
            mtp_enabled,
            mtp_acc,
            spec_al,
            verify_steps,
            draft_ms,
            verify_ms,
            commit_ms,
            rollbacks,
        ) = match out.mtp_stats {
            Some(s) => (
                true,
                s.acceptance_rate,
                s.mean_tokens_per_step,
                s.verify_steps,
                s.draft_ms,
                s.verify_ms,
                s.commit_ms,
                s.proposed_drafts.saturating_sub(s.accepted_drafts),
            ),
            None => (false, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0),
        };
        let total_steps = verify_steps.saturating_add(out.constrained_steps);
        let step_ms = if total_steps > 0 {
            (timings.decode_secs * 1_000.0) / (total_steps as f64)
        } else if extra_toks > 0 {
            (timings.decode_secs * 1_000.0) / (extra_toks as f64)
        } else {
            0.0
        };
        let rec = RequestTelemetry {
            ts_unix_ms: now_unix_ms(),
            id: req.id.0,
            messages_count: req.messages.len(),
            tools_in: req.tools.len(),
            reasoning_effort: effort_label(req.reasoning_effort),
            max_tokens,
            temp: req.sampling.temperature,
            top_p: req.sampling.top_p,
            top_k: req.sampling.top_k,
            prompt_tokens: cache.prompt_tokens,
            cached_tokens: cache.prefix_reused + cache.stitched,
            prefix_reused_tokens: cache.prefix_reused,
            stitched_tokens: cache.stitched,
            recomputed_tokens: cache.recomputed,
            cache_mode: cache.cache_mode,
            hot_hit: cache.hot_hit,
            parked_hot: cache.parked_hot,
            hot_rewind_tokens: cache.hot_rewind_tokens,
            hot_checkpoints: cache.hot_checkpoints,
            hot_miss_reason: cache.hot_miss_reason,
            diverged_at: cache.diverged_at,
            ssd_hydrated_chunks: cache.ssd_hydrated,
            ssd_recorded_chunks: cache.ssd_recorded,
            ssd_total_mb: bytes_to_unit(cache.ssd_total_bytes, 1_000_000.0),
            queue_wait_ms: timings.queue_wait_ms,
            tokenize_ms: timings.tokenize_ms,
            ssd_hydrate_ms: timings.ssd_hydrate_ms,
            prefill_ms: timings.prefill_ms,
            first_tok_ms: timings.first_tok_ms,
            ttft_ms: timings.ttft_ms,
            materialize_ms: timings.materialize_ms,
            decode_ms: timings.decode_secs * 1_000.0,
            total_ms: timings.total_ms,
            completion_tokens: out.completion_tokens,
            think_chars: out.think_chars,
            content_chars: out.content_chars,
            tool_calls_out: out.tool_calls_out.to_vec(),
            decode_tok_s,
            step_ms,
            mtp_enabled,
            mtp_acceptance_rate: mtp_acc,
            spec_al,
            mtp_verify_steps: verify_steps,
            mtp_draft_ms: draft_ms,
            mtp_verify_ms: verify_ms,
            mtp_commit_ms: commit_ms,
            mtp_rollbacks: rollbacks,
            phys_gb_before: bytes_to_unit(mem.phys_before, 1_000_000_000.0),
            phys_gb_after: bytes_to_unit(mem.phys_after, 1_000_000_000.0),
            gpu_active_gb_before: bytes_to_unit(mem.gpu_active_before, 1_000_000_000.0),
            gpu_active_gb_after: bytes_to_unit(mem.gpu_active_after, 1_000_000_000.0),
            gpu_peak_gb: bytes_to_unit(mem.gpu_peak, 1_000_000_000.0),
            live_kv_mb: bytes_to_unit(mem.live_kv_bytes, 1_000_000.0),
            live_indexer_mb: bytes_to_unit(mem.live_indexer_bytes, 1_000_000.0),
            hypic_ram_mb: bytes_to_unit(mem.hypic_ram_bytes, 1_000_000.0),
            finish_reason: if out.cancelled {
                "Cancelled".to_owned()
            } else {
                format!("{:?}", out.finish_reason)
            },
            cancelled: out.cancelled,
        };
        self.emit(&rec);
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn build_finished_event(
        cache: CacheSummary,
        ttft_ms: f64,
        decode_secs: f64,
        completion_tokens: usize,
        mtp_stats: Option<&MtpDecodeStats>,
        finish_reason: FinishReason,
    ) -> GenerationEvent {
        let extra = completion_tokens.saturating_sub(1);
        let decode_tok_s = if decode_secs > 1e-6 && extra > 0 {
            (extra as f64) / decode_secs
        } else {
            0.0
        };
        let (mtp_enabled, mtp_acceptance_rate) =
            mtp_stats.map_or((false, 0.0), |s| (true, s.acceptance_rate));
        GenerationEvent::Finished {
            finish_reason,
            usage: UsageStats {
                prompt_tokens: cache.prompt_tokens,
                cached_tokens: cache.prefix_reused + cache.stitched,
                completion_tokens,
            },
            metrics: InferenceMetrics {
                ttft_ms,
                decode_tok_s,
                hypic_prefix_reused_tokens: cache.prefix_reused,
                hypic_stitched_tokens: cache.stitched,
                hypic_recomputed_tokens: cache.recomputed,
                ssd_hydrated_chunks: cache.ssd_hydrated,
                mtp_enabled,
                mtp_acceptance_rate,
                hot_session_hit: cache.hot_hit,
            },
        }
    }

    fn emit(&self, rec: &RequestTelemetry) {
        let tools_out = if rec.tool_calls_out.is_empty() {
            "-".to_owned()
        } else {
            rec.tool_calls_out.join(",")
        };
        tracing::info!(
            id = rec.id,
            mode = rec.cache_mode,
            prompt = rec.prompt_tokens,
            cached = rec.cached_tokens,
            recomp = rec.recomputed_tokens,
            stitch = rec.stitched_tokens,
            hot = rec.hot_hit,
            parked = rec.parked_hot,
            rewind = rec.hot_rewind_tokens,
            ckpts = rec.hot_checkpoints,
            miss = rec.hot_miss_reason,
            div_at = ?rec.diverged_at,
            ssd_r = rec.ssd_hydrated_chunks,
            ssd_w = rec.ssd_recorded_chunks,
            q_ms = format_args!("{:.1}", rec.queue_wait_ms),
            tok_ms = format_args!("{:.1}", rec.tokenize_ms),
            hyd_ms = format_args!("{:.1}", rec.ssd_hydrate_ms),
            pre_ms = format_args!("{:.1}", rec.prefill_ms),
            mat_ms = format_args!("{:.1}", rec.materialize_ms),
            ttft_ms = format_args!("{:.1}", rec.ttft_ms),
            comp = rec.completion_tokens,
            dec_ts = format_args!("{:.2}", rec.decode_tok_s),
            step_ms = format_args!("{:.2}", rec.step_ms),
            d_ms = format_args!(
                "{:.2}",
                if rec.mtp_verify_steps > 0 {
                    rec.mtp_draft_ms
                        / f64::from(u32::try_from(rec.mtp_verify_steps).unwrap_or(u32::MAX))
                } else {
                    0.0
                }
            ),
            v_ms = format_args!(
                "{:.2}",
                if rec.mtp_verify_steps > 0 {
                    rec.mtp_verify_ms
                        / f64::from(u32::try_from(rec.mtp_verify_steps).unwrap_or(u32::MAX))
                } else {
                    0.0
                }
            ),
            c_ms = format_args!(
                "{:.2}",
                if rec.mtp_verify_steps > 0 {
                    rec.mtp_commit_ms
                        / f64::from(u32::try_from(rec.mtp_verify_steps).unwrap_or(u32::MAX))
                } else {
                    0.0
                }
            ),
            mtp_acc = format_args!("{:.3}", rec.mtp_acceptance_rate),
            al = format_args!("{:.2}", rec.spec_al),
            rollbacks = rec.mtp_rollbacks,
            gpu_gb = format_args!("{:.2}", rec.gpu_active_gb_after),
            phys_gb = format_args!("{:.2}", rec.phys_gb_after),
            kv_mb = format_args!("{:.1}", rec.live_kv_mb),
            store_mb = format_args!("{:.1}", rec.hypic_ram_mb),
            tools_in = rec.tools_in,
            tools_out = %tools_out,
            effort = rec.reasoning_effort,
            think_ch = rec.think_chars,
            temp = format_args!("{:.2}", rec.temp),
            finish = %rec.finish_reason,
            "request telemetry"
        );
        if let Some(jsonl) = self.jsonl.as_ref()
            && let Ok(line) = serde_json::to_string(rec)
        {
            jsonl
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(&line, Instant::now());
        }
    }
}

const fn effort_label(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "off",
        ReasoningEffort::Low => "low",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

fn now_unix_ms() -> u64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    u64::try_from(millis).unwrap_or(u64::MAX)
}

#[allow(clippy::cast_precision_loss)]
fn bytes_to_unit(bytes: u64, unit: f64) -> f64 {
    (bytes as f64) / unit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonl_buffers_by_count_and_age_then_rotates_at_cap() {
        let dir = std::env::temp_dir().join(format!("oxil_telemetry_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        assert!(fs::create_dir_all(&dir).is_ok());
        let path = dir.join("telemetry.jsonl");
        let len = |p: &Path| fs::metadata(p).map_or(0, |m| m.len());
        let line = "x".repeat(99);
        let t0 = Instant::now();
        let mut buf = JsonlBuffer::new(path.clone(), 4_000);
        for _ in 0..FLUSH_ENTRIES - 1 {
            buf.push(&line, t0);
        }
        assert_eq!(len(&path), 0, "nothing written below the batch size");
        buf.push(&line, t0);
        assert_eq!(len(&path), 3_200);
        buf.push(&line, t0);
        buf.push(&line, t0 + FLUSH_INTERVAL);
        assert_eq!(len(&path), 3_400, "age triggers a flush");
        for _ in 0..FLUSH_ENTRIES {
            buf.push(&line, t0);
        }
        assert_eq!(len(&dir.join("telemetry.jsonl.old")), 3_400);
        assert_eq!(len(&path), 3_200);
        buf.push(&line, t0);
        drop(buf);
        assert_eq!(len(&path), 3_300, "drop flushes the tail");
        let _ = fs::remove_dir_all(&dir);
    }
}
