//! Shared SSE streaming stream adapter with drop-cancellation and telemetry JSON helpers.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::response::sse::Event;
use futures_core::Stream;
use oxil_engine::{InferenceMetrics, RequestId};
use serde::Serialize;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

/// Allocates a monotonically increasing request identifier.
pub(crate) fn next_request_id() -> RequestId {
    RequestId(NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed))
}

/// Returns current UNIX epoch seconds.
pub(crate) fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Serializable `x_oxil` telemetry block attached to `OpenAI` & Anthropic responses.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct OxilMetricsJson {
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub hypic_prefix_reused_tokens: usize,
    pub hypic_stitched_tokens: usize,
    pub hypic_recomputed_tokens: usize,
    pub ssd_hydrated_chunks: usize,
    pub mtp_enabled: bool,
    pub mtp_acceptance_rate: f64,
    pub hot_session_hit: bool,
}

impl From<InferenceMetrics> for OxilMetricsJson {
    fn from(m: InferenceMetrics) -> Self {
        let prompt =
            m.hypic_prefix_reused_tokens + m.hypic_stitched_tokens + m.hypic_recomputed_tokens;
        let cached = m.hypic_prefix_reused_tokens + m.hypic_stitched_tokens;
        let mode = if m.hot_session_hit {
            "hot_live"
        } else if m.hypic_stitched_tokens > 0 || m.ssd_hydrated_chunks > 0 {
            "stitch"
        } else {
            "cold"
        };
        crate::health_diag::record_request_summary(
            None,
            prompt,
            cached,
            m.ttft_ms,
            m.decode_tok_s,
            m.hypic_recomputed_tokens,
            mode,
        );
        Self {
            ttft_ms: (m.ttft_ms * 100.0).round() / 100.0,
            decode_tok_s: (m.decode_tok_s * 100.0).round() / 100.0,
            hypic_prefix_reused_tokens: m.hypic_prefix_reused_tokens,
            hypic_stitched_tokens: m.hypic_stitched_tokens,
            hypic_recomputed_tokens: m.hypic_recomputed_tokens,
            ssd_hydrated_chunks: m.ssd_hydrated_chunks,
            mtp_enabled: m.mtp_enabled,
            mtp_acceptance_rate: (m.mtp_acceptance_rate * 10_000.0).round() / 10_000.0,
            hot_session_hit: m.hot_session_hit,
        }
    }
}

/// SSE [`Stream`] adapter that cancels GPU generation immediately when the HTTP client disconnects.
pub(crate) struct CancelOnDropSseStream {
    rx: mpsc::UnboundedReceiver<Result<Event, Infallible>>,
    cancel: CancellationToken,
}

impl CancelOnDropSseStream {
    pub(crate) const fn new(
        rx: mpsc::UnboundedReceiver<Result<Event, Infallible>>,
        cancel: CancellationToken,
    ) -> Self {
        Self { rx, cancel }
    }
}

impl Drop for CancelOnDropSseStream {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

impl Stream for CancelOnDropSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}
