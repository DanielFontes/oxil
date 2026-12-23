//! Shared solo (`B = 1`) yieldable decode state, `DFlash2` lossless speculative loop,
//! and incremental Muse Glimmer stream router shared across solo and continuous-batching paths.

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::TokenId;
use oxil_metal::ffi_sampling::{GpuSampleRowDescFfi, ROW_FLAG_HAS_PENALTY};
use oxil_metal::univ::DirectUnivEngine;

use crate::univ::hot_pool::metal_err;
use crate::univ::sample::sample_logits;
use crate::univ::{
    UnivFamily, UnivStreamEvent, UniversalConfig, UniversalGenOutcome, UniversalGenParams,
    parse_universal_completion,
};
use crate::{ModelError, Qwen4Tokenizer, SplitMix64, Utf8StreamDecoder};

#[path = "solo_glimmer.rs"]
mod glimmer;

/// Outcome of one yieldable solo decode loop invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoloLoopStop {
    /// Generation finished cleanly (EOS, stop sequence, `max_tokens`, or client cancel).
    Finished,
    /// Yielded cleanly at a committed step boundary so a waiting peer joins `B >= 2` batching.
    Yielded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlimmerRouteState {
    Header,
    Reasoning,
    Content,
    Tool,
}

/// Real-time incremental router separating Muse Glimmer `to=self` reasoning from `to=user` text
/// and suppressing `<atem:function_calls>` blocks from raw visible content streaming.
pub struct GlimmerStreamRouter {
    is_glimmer: bool,
    state: GlimmerRouteState,
    pending: String,
}

impl GlimmerStreamRouter {
    /// Creates a new incremental router for `is_glimmer` and whether `to=user` was prefilled.
    #[must_use]
    pub fn new(is_glimmer: bool, prefilled_user: bool) -> Self {
        let state = if is_glimmer && !prefilled_user {
            GlimmerRouteState::Header
        } else {
            GlimmerRouteState::Content
        };
        Self {
            is_glimmer,
            state,
            pending: String::new(),
        }
    }

    /// Feeds one decoded UTF-8 piece and emits visible content / reasoning deltas.
    pub fn push<F: FnMut(UnivStreamEvent)>(&mut self, piece: &str, on_event: &mut F) {
        self.pending.push_str(piece);
        if !self.is_glimmer {
            self.drain_standard(on_event);
            return;
        }
        loop {
            if self.state == GlimmerRouteState::Header {
                let Some(pos) = self.pending.find("<|message|>") else {
                    break;
                };
                let h = self.pending[..pos].trim();
                self.state = if h.contains("to=self") {
                    GlimmerRouteState::Reasoning
                } else if !h.contains("to=user")
                    && !h.contains("to=commentary")
                    && h.contains("to=")
                {
                    GlimmerRouteState::Tool
                } else {
                    GlimmerRouteState::Content
                };
                self.pending.drain(..pos + 11);
            } else if let Some(pos) = self.pending.find("<|eom|>") {
                self.drain_tag(pos, 7, GlimmerRouteState::Header, on_event);
            } else if let Some(pos) = self.pending.find("<atem:function_calls>") {
                self.drain_tag(pos, 21, GlimmerRouteState::Tool, on_event);
            } else {
                self.flush_or_buffer(24, on_event);
                break;
            }
        }
    }

    fn drain_tag<F: FnMut(UnivStreamEvent)>(
        &mut self,
        pos: usize,
        len: usize,
        next: GlimmerRouteState,
        f: &mut F,
    ) {
        let before = self.pending[..pos].to_owned();
        self.emit_body(&before, f);
        self.pending.drain(..pos + len);
        self.state = next;
    }

    fn flush_or_buffer<F: FnMut(UnivStreamEvent)>(&mut self, keep: usize, f: &mut F) {
        if !self.pending.contains('<') {
            let chunk = std::mem::take(&mut self.pending);
            self.emit_body(&chunk, f);
        } else if let Some(mut cut) = self.pending.len().checked_sub(keep) {
            while cut > 0 && !self.pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let chunk = self.pending[..cut].to_owned();
                self.pending.drain(..cut);
                self.emit_body(&chunk, f);
            }
        }
    }

    fn drain_standard<F: FnMut(UnivStreamEvent)>(&mut self, on_event: &mut F) {
        const TAGS: [(&str, GlimmerRouteState); 4] = [
            ("<think>", GlimmerRouteState::Reasoning),
            ("</think>", GlimmerRouteState::Content),
            ("<tool_call>", GlimmerRouteState::Tool),
            ("</tool_call>", GlimmerRouteState::Content),
        ];
        while let Some((pos, len, next)) = TAGS
            .iter()
            .filter_map(|&(t, s)| self.pending.find(t).map(|p| (p, t.len(), s)))
            .min_by_key(|&(p, _, _)| p)
        {
            self.drain_tag(pos, len, next, on_event);
        }
        self.flush_or_buffer(12, on_event);
    }

    /// Flushes any trailing buffered characters at end-of-stream.
    pub fn flush<F: FnMut(UnivStreamEvent)>(&mut self, on_event: &mut F) {
        if !self.pending.is_empty() && self.state != GlimmerRouteState::Header {
            let rem = std::mem::take(&mut self.pending);
            self.emit_body(&rem, on_event);
        }
    }

    fn emit_body<F: FnMut(UnivStreamEvent)>(&self, text: &str, on_event: &mut F) {
        if text.is_empty() {
            return;
        }
        match self.state {
            GlimmerRouteState::Reasoning => on_event(UnivStreamEvent::Reasoning(text.to_owned())),
            GlimmerRouteState::Content => on_event(UnivStreamEvent::Content(text.to_owned())),
            GlimmerRouteState::Header | GlimmerRouteState::Tool => {}
        }
    }
}

/// Complete live decode state of one Universal stream — preserves UTF-8, `GlimmerStreamRouter`,
/// RNG, `presence_penalty` history, and exact KV token history seamlessly across `B=1 <-> B>=2`.
pub struct UnivDecodeState {
    /// All token IDs currently committed inside this stream's KV cache (`len == kv_pos`).
    pub slot_tokens: Vec<u32>,
    /// Next generated token to feed as input into the next GPU decode step.
    pub next_tok: u32,
    /// Accumulated decoded text (used for stop sequences and final tool-call parsing).
    pub raw_text: String,
    /// Emitted completion token IDs (excluding EOS).
    pub comp_ids: Vec<u32>,
    /// Incremental UTF-8 byte decoder.
    pub utf8: Utf8StreamDecoder,
    /// Incremental Muse Glimmer channel router.
    pub stream_router: GlimmerStreamRouter,
    /// Deterministic PRNG preserved across solo <-> batch transitions.
    pub rng: SplitMix64,
    /// Tracks distinct emitted tokens for exact OpenAI `presence_penalty`.
    pub seen_tokens: Option<HashSet<u32>>,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Prompt tokens reused from KV cache (`HotLive` / `HotEscRewind` / `HotFork`).
    pub reused_tokens: usize,
    /// Whether Muse Glimmer `to=user` channel header was prefilled in the prompt.
    pub prefilled_user: bool,
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Instant decode phase began (after first token).
    pub decode_start: Instant,
    /// Total target verify / decode steps executed.
    pub verify_steps: usize,
    /// Total accepted tokens across verify / decode steps.
    pub accepted_total: usize,
    /// Cumulative `DFlash2` draft time in milliseconds.
    pub draft_ms: f64,
    /// Cumulative target verify/decode time in milliseconds.
    pub verify_ms: f64,
    /// Effective `DFlash2` draft block size (`1` if none).
    pub effective_block: usize,
    window: glimmer::AcceptanceWindow,
    /// Final finish reason (`"stop"`, `"length"`, or `"tool_calls"`).
    pub finish_reason: &'static str,
    /// True once EOS or a stop sequence has been reached.
    pub stopped: bool,
}

impl UnivDecodeState {
    /// Initializes live decode state immediately after prompt prefill and emits `first_tok` if
    /// `params.max_tokens > 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_after_prefill<F: FnMut(UnivStreamEvent)>(
        config: &UniversalConfig,
        tokenizer: &Qwen4Tokenizer,
        prompt_ids: &[u32],
        reused_tokens: usize,
        prefilled_user: bool,
        first_tok: u32,
        rng: SplitMix64,
        params: &UniversalGenParams,
        ttft_ms: f64,
        on_event: &mut F,
    ) -> Self {
        let has_penalty = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
        let mut st = Self {
            slot_tokens: prompt_ids.to_vec(),
            next_tok: first_tok,
            raw_text: String::new(),
            comp_ids: Vec::with_capacity(params.max_tokens.min(4096)),
            utf8: Utf8StreamDecoder::new(),
            stream_router: GlimmerStreamRouter::new(
                config.family == UnivFamily::MuseGlimmer,
                prefilled_user,
            ),
            rng,
            seen_tokens: has_penalty.then(HashSet::new),
            prompt_tokens: prompt_ids.len(),
            reused_tokens,
            prefilled_user,
            ttft_ms,
            decode_start: Instant::now(),
            verify_steps: 0,
            accepted_total: 0,
            draft_ms: 0.0,
            verify_ms: 0.0,
            effective_block: 1,
            window: glimmer::AcceptanceWindow::default(),
            finish_reason: "length",
            stopped: false,
        };
        if params.max_tokens == 0 {
            st.stopped = true;
            return st;
        }
        let hit_stop = st.push_token(first_tok, config, tokenizer, &params.stop, on_event);
        if let Some(seen) = st.seen_tokens.as_mut() {
            seen.insert(first_tok);
        }
        if hit_stop {
            (st.finish_reason, st.stopped) = ("stop", true);
        }
        st
    }

    /// Pushes one emitted token through EOS check, UTF-8 decoding, `GlimmerStreamRouter`, and stop
    /// sequence matching. Returns `true` if generation must stop now.
    pub fn push_token<F: FnMut(UnivStreamEvent)>(
        &mut self,
        tok: u32,
        config: &UniversalConfig,
        tokenizer: &Qwen4Tokenizer,
        stop: &[String],
        on_event: &mut F,
    ) -> bool {
        if config.eos_token_ids.contains(&tok) {
            return true;
        }
        self.comp_ids.push(tok);
        let piece = self.utf8.push_bytes(tokenizer.token_bytes(TokenId(tok)));
        if !piece.is_empty() {
            self.raw_text.push_str(&piece);
            self.stream_router.push(&piece, on_event);
        }
        stop.iter()
            .any(|s| !s.is_empty() && self.raw_text.ends_with(s))
    }

    /// Flushes trailing UTF-8 + router buffers, parses tool calls, and builds [`UniversalGenOutcome`].
    #[allow(clippy::cast_precision_loss)]
    pub fn finalize<F: FnMut(UnivStreamEvent)>(
        mut self,
        config: &UniversalConfig,
        kv_cache_bytes: u64,
        on_event: &mut F,
    ) -> (UniversalGenOutcome, Vec<u32>) {
        let tail = self.utf8.finish();
        if !tail.is_empty() {
            self.raw_text.push_str(&tail);
            self.stream_router.push(&tail, on_event);
        }
        self.stream_router.flush(on_event);
        let secs = self.decode_start.elapsed().as_secs_f64();
        let n_gen = self.comp_ids.len().saturating_sub(1);
        let decode_tok_s = if secs > 1e-4 && n_gen > 0 {
            n_gen as f64 / secs
        } else {
            0.0
        };
        let mean_accept_len = if self.verify_steps > 0 {
            self.accepted_total as f64 / self.verify_steps as f64
        } else {
            1.0
        };
        let parsed = parse_universal_completion(config.family, &self.raw_text, self.prefilled_user);
        if !parsed.tool_calls.is_empty() {
            self.finish_reason = "tool_calls";
        }
        let outcome = UniversalGenOutcome {
            parsed,
            completion_tokens: self.comp_ids.len(),
            completion_token_ids: self.comp_ids,
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.reused_tokens,
            ttft_ms: self.ttft_ms,
            decode_tok_s,
            mean_accept_len,
            draft_ms: self.draft_ms,
            verify_ms: self.verify_ms,
            verify_steps: self.verify_steps,
            block_size: self.effective_block,
            finish_reason: self.finish_reason,
            kv_cache_bytes,
        };
        (outcome, self.slot_tokens)
    }
}

/// Runs the yieldable solo (`B = 1`) decode loop (`DFlash2` speculative when loaded, else `M = 1`)
/// on the currently bound slot of `engine`.
#[allow(clippy::too_many_arguments)]
pub fn run_solo_decode_loop<F, C, Y>(
    engine: &DirectUnivEngine,
    config: &UniversalConfig,
    tokenizer: &Qwen4Tokenizer,
    params: &UniversalGenParams,
    st: &mut UnivDecodeState,
    on_event: &mut F,
    is_cancelled: &C,
    should_yield: &Y,
) -> Result<SoloLoopStop, ModelError>
where
    F: FnMut(UnivStreamEvent),
    C: Fn() -> bool,
    Y: Fn() -> bool,
{
    if st.stopped || st.comp_ids.len() >= params.max_tokens || is_cancelled() {
        if engine.has_dflash() {
            let _ = engine.dflash_cancel_ahead();
        }
        return Ok(SoloLoopStop::Finished);
    }
    if engine.has_dflash() {
        if config.family == UnivFamily::MuseGlimmer && glimmer::requested(params) {
            return glimmer::run(
                engine,
                config,
                tokenizer,
                params,
                st,
                on_event,
                is_cancelled,
                should_yield,
            );
        }
        let res = super::solo_dflash::run_solo_dflash_loop(
            engine,
            config,
            tokenizer,
            params,
            st,
            on_event,
            is_cancelled,
            should_yield,
        );
        if !matches!(res, Ok(SoloLoopStop::Finished)) {
            let _ = engine.dflash_cancel_ahead();
        }
        return res;
    }

    // Standard M = 1 Direct Metal 4 decode loop (zero-readback GPU exact sampling).
    let has_pen = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
    let (fast_greedy, vocab) = (params.temperature <= 1e-5 && !has_pen, config.vocab_size);
    let mut pw = if has_pen {
        vec![0u32; vocab]
    } else {
        Vec::new()
    };
    for &id in st.seen_tokens.iter().flatten() {
        if let Some(s) = pw.get_mut(id as usize) {
            *s = 1;
        }
    }
    let pstride = if has_pen {
        u32::try_from(vocab).unwrap_or(0)
    } else {
        0
    };
    while st.comp_ids.len() < params.max_tokens {
        if is_cancelled() || should_yield() {
            return Ok(if is_cancelled() {
                SoloLoopStop::Finished
            } else {
                SoloLoopStop::Yielded
            });
        }
        let tv = Instant::now();
        let sampled = if fast_greedy {
            let v = engine
                .decode_step(&[st.next_tok], None)
                .map_err(metal_err)?;
            v.first().copied().unwrap_or(0)
        } else {
            let r = build_gpu_sample_row(params, has_pen, st.rng.next_f32());
            let o = engine
                .decode_step_sampled(&[st.next_tok], &[], &[r], &pw, pstride, &[], 0)
                .map_err(metal_err)?;
            o.tokens.first().copied().unwrap_or(0)
        };
        st.verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
        st.slot_tokens.push(st.next_tok);
        (st.verify_steps, st.accepted_total, st.next_tok) =
            (st.verify_steps + 1, st.accepted_total + 1, sampled);
        if let Some(seen) = st.seen_tokens.as_mut() {
            seen.insert(sampled);
        }
        if let Some(slot) = pw.get_mut(sampled as usize) {
            *slot = 1;
        }
        if st.push_token(sampled, config, tokenizer, &params.stop, on_event) {
            (st.finish_reason, st.stopped) = ("stop", true);
            return Ok(SoloLoopStop::Finished);
        }
    }
    Ok(SoloLoopStop::Finished)
}

fn build_gpu_sample_row(p: &UniversalGenParams, has_pen: bool, u_draw: f32) -> GpuSampleRowDescFfi {
    let mut r = GpuSampleRowDescFfi::neutral();
    let pick = |c, v, d| if c { v } else { d };
    r.temperature = pick(p.temperature > 1e-5, p.temperature, 0.0);
    r.top_p = pick(p.top_p > 0.0 && p.top_p < 1.0, p.top_p, 1.0);
    r.min_p = pick(p.min_p > 0.0 && p.min_p.is_finite(), p.min_p, 0.0);
    (r.top_k, r.u_draw) = (u32::try_from(p.top_k).unwrap_or(0), u_draw);
    r.presence_penalty = pick(has_pen, p.presence_penalty, 0.0);
    if has_pen {
        (r.row_flags, r.lane_id) = (ROW_FLAG_HAS_PENALTY, 0);
    }
    r
}

/// Samples one token for a batch row using heterogeneous per-row sampling + exact presence penalty.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn sample_univ_batch_row(
    argmax_tok: u32,
    logits_row: Option<&[f32]>,
    p: &UniversalGenParams,
    seen: Option<&HashSet<u32>>,
    rng: &mut SplitMix64,
) -> u32 {
    let has_pen = p.presence_penalty.is_finite() && p.presence_penalty != 0.0;
    let Some(row) = logits_row.filter(|_| p.temperature > 1e-5 || has_pen) else {
        return argmax_tok;
    };
    let (t, tp, tk, mp, pp) = (p.temperature, p.top_p, p.top_k, p.min_p, p.presence_penalty);
    sample_logits(row, t, tp, tk, mp, pp, seen, &[], rng)
}
