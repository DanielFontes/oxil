//! Shared solo (`B = 1`) yieldable decode state, `DFlash2` lossless speculative loop,
//! and incremental Muse Glimmer stream router shared across solo and continuous-batching paths.

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::TokenId;
use oxil_metal::univ::{DirectUnivEngine, UnivVerification};

use crate::univ::sample::{
    argmax_penalized, build_filtered_probs, leviathan_spec_accept, sample_from_probs, sample_logits,
};
use crate::univ::{
    UnivFamily, UnivStreamEvent, UniversalConfig, UniversalGenOutcome, UniversalGenParams,
    parse_universal_completion,
};
use crate::{ModelError, Qwen4Tokenizer, SplitMix64, Utf8StreamDecoder};

#[path = "predraft.rs"]
mod predraft;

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
                if let Some(pos) = self.pending.find("<|message|>") {
                    let hdr = self.pending[..pos].trim();
                    self.state = if hdr.contains("to=self") {
                        GlimmerRouteState::Reasoning
                    } else if !hdr.contains("to=user")
                        && !hdr.contains("to=commentary")
                        && hdr.contains("to=")
                    {
                        GlimmerRouteState::Tool
                    } else {
                        GlimmerRouteState::Content
                    };
                    self.pending.drain(..pos + 11);
                    continue;
                }
                break;
            }
            if let Some(pos) = self.pending.find("<|eom|>") {
                let before = self.pending[..pos].to_owned();
                self.emit_body(&before, on_event);
                self.pending.drain(..pos + 7);
                self.state = GlimmerRouteState::Header;
                continue;
            }
            if let Some(pos) = self.pending.find("<atem:function_calls>") {
                let before = self.pending[..pos].to_owned();
                self.emit_body(&before, on_event);
                self.pending.drain(..pos + 21);
                self.state = GlimmerRouteState::Tool;
                continue;
            }
            if !self.pending.contains('<') {
                let chunk = std::mem::take(&mut self.pending);
                self.emit_body(&chunk, on_event);
                break;
            }
            // Keep up to 24 bytes buffered while a `<` prefix might complete `<|eom|>` / `<atem:function_calls>`.
            self.emit_safe_prefix(24, on_event);
            break;
        }
    }

    fn drain_standard<F: FnMut(UnivStreamEvent)>(&mut self, on_event: &mut F) {
        const TAGS: [(&str, GlimmerRouteState); 4] = [
            ("<think>", GlimmerRouteState::Reasoning),
            ("</think>", GlimmerRouteState::Content),
            ("<tool_call>", GlimmerRouteState::Tool),
            ("</tool_call>", GlimmerRouteState::Content),
        ];
        loop {
            let earliest = TAGS
                .iter()
                .filter_map(|&(tag, next)| self.pending.find(tag).map(|p| (p, tag.len(), next)))
                .min_by_key(|&(p, _, _)| p);
            if let Some((pos, len, next_state)) = earliest {
                let before = self.pending[..pos].to_owned();
                self.emit_body(&before, on_event);
                self.pending.drain(..pos + len);
                self.state = next_state;
                continue;
            }
            if !self.pending.contains('<') {
                let chunk = std::mem::take(&mut self.pending);
                self.emit_body(&chunk, on_event);
                break;
            }
            // Keep up to 12 bytes buffered while a `<` prefix might complete a tag.
            self.emit_safe_prefix(12, on_event);
            break;
        }
    }

    fn emit_safe_prefix<F: FnMut(UnivStreamEvent)>(&mut self, keep: usize, on_event: &mut F) {
        if self.pending.len() > keep {
            let mut cut = self.pending.len() - keep;
            while cut > 0 && !self.pending.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let chunk = self.pending[..cut].to_owned();
                self.pending.drain(..cut);
                self.emit_body(&chunk, on_event);
            }
        }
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
    window: AcceptanceWindow,
    /// Final finish reason (`"stop"`, `"length"`, or `"tool_calls"`).
    pub finish_reason: &'static str,
    /// True once EOS or a stop sequence has been reached.
    pub stopped: bool,
}

#[derive(Debug, Clone, Default)]
struct AcceptanceWindow {
    steps: usize,
    accepted: usize,
    proposed: usize,
}

impl AcceptanceWindow {
    fn observe(
        &mut self,
        width: usize,
        committed: usize,
        ceiling: usize,
        tree_depth: u32,
    ) -> usize {
        self.steps += 1;
        self.accepted += committed - 1; // The anchor is never a proposal.
        self.proposed += if tree_depth == 0 {
            width - 1
        } else {
            tree_depth as usize
        };
        if self.steps < 8 {
            return width;
        }
        let window = std::mem::take(self);
        if window.accepted * 5 < window.proposed * 2 {
            if width > 8 { 8 } else { 4 }
        } else if window.accepted * 4 >= window.proposed * 3 {
            (width * 2).min(ceiling)
        } else {
            width
        }
    }
}

#[test]
fn adaptive_window_excludes_anchor_and_respects_ceiling() {
    let mut window = AcceptanceWindow::default();
    for (width, committed, ceiling, expected) in [
        (16, 1, 16, 8),
        (8, 3, 8, 4),
        (4, 3, 8, 4),
        (4, 4, 8, 8),
        (8, 8, 8, 8),
        (8, 8, 16, 16),
    ] {
        for _ in 0..7 {
            assert_eq!(window.observe(width, committed, ceiling, 0), width);
        }
        assert_eq!(window.observe(width, committed, ceiling, 0), expected);
    }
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
            window: AcceptanceWindow::default(),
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
            st.finish_reason = "stop";
            st.stopped = true;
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
        !stop.is_empty()
            && stop
                .iter()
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

        let decode_secs = self.decode_start.elapsed().as_secs_f64();
        let gen_after_first = self.comp_ids.len().saturating_sub(1);
        let decode_tok_s = if decode_secs > 1e-4 && gen_after_first > 0 {
            gen_after_first as f64 / decode_secs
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
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
        return Ok(SoloLoopStop::Finished);
    }

    let has_penalty = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
    let fast_greedy = params.temperature <= 1e-5 && !has_penalty;
    let greedy_penalized = params.temperature <= 1e-5 && has_penalty;
    let vocab = config.vocab_size;

    if engine.has_dflash() {
        let block_size = engine.optimal_dflash_block().clamp(2, 16);
        let adaptive = config.family == UnivFamily::MuseGlimmer && engine.adaptive_dflash_block();
        let switch = |key| std::env::var_os(key).is_none_or(|value| value == "1");
        let glimmer = config.family == UnivFamily::MuseGlimmer && switch("OXIL_UNIV_GLIMMER_OPTS");
        let enabled = |key| glimmer && switch(key);
        let tree = enabled("OXIL_UNIV_DFLASH_TREE");
        let sparse_temp = if !has_penalty && enabled("OXIL_UNIV_DFLASH_SPARSE") {
            params.temperature
        } else {
            0.0
        };
        if !adaptive || !(4..=block_size).contains(&st.effective_block) {
            st.effective_block = block_size;
        }
        let mut block_logits = if fast_greedy {
            Vec::new()
        } else {
            vec![0.0_f32; block_size * vocab]
        };
        if should_yield() {
            return Ok(SoloLoopStop::Yielded);
        }
        let rem0 = params.max_tokens - st.comp_ids.len();
        let init_b = st.effective_block.min(rem0.saturating_add(1)).max(2);
        let td0 = Instant::now();
        let mut draft = engine
            .dflash_draft(st.next_tok, u32::try_from(init_b).unwrap_or(2))
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        st.draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

        return predraft::with_worker(engine, enabled("OXIL_UNIV_DFLASH_PREDRAFT"), |worker| {
            while st.comp_ids.len() < params.max_tokens {
                if is_cancelled() {
                    return Ok(SoloLoopStop::Finished);
                }
                let cur_len = draft.len();
                let tv = Instant::now();
                let target = engine
                    .verify_draft(&draft, &mut block_logits, tree, sparse_temp)
                    .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
                st.verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                st.verify_steps += 1;

                let mut emitted = [0u32; 16];
                let (n_commit, path) = verify_dflash_block(
                    &draft,
                    &target,
                    &block_logits,
                    vocab,
                    fast_greedy,
                    greedy_penalized,
                    params,
                    st.seen_tokens.as_ref(),
                    &mut st.rng,
                    &mut emitted,
                );
                let select = |count: usize| -> Result<(), ModelError> {
                    if target.tree_depth != 0 {
                        engine
                            .select_leaf(path[count - 1])
                            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
                    }
                    Ok(())
                };
                let remaining = params.max_tokens - st.comp_ids.len();
                let mut next_window = st.window.clone();
                let width = if adaptive && cur_len == st.effective_block {
                    next_window.observe(cur_len, n_commit, block_size, target.tree_depth)
                } else {
                    st.effective_block
                };
                let next_b = width
                    .min(remaining.saturating_sub(n_commit).saturating_add(1))
                    .max(2);
                let job = predraft::Job {
                    count: u32::try_from(n_commit).unwrap_or(1),
                    anchor: emitted[n_commit - 1],
                    width: u32::try_from(next_b).unwrap_or(2),
                };
                // Only launch when every selected input is guaranteed to be consumed.
                let early = if let Some(worker) = worker.filter(|_| {
                    remaining > n_commit
                        && params.stop.is_empty()
                        && !emitted[..n_commit]
                            .iter()
                            .any(|id| config.eos_token_ids.contains(id))
                        && !is_cancelled()
                        && !should_yield()
                }) {
                    select(n_commit)?;
                    Some(worker.start(job)?)
                } else {
                    None
                };
                let mut hit_stop = false;
                let mut consumed = 0usize;
                for &tok in &emitted[..n_commit] {
                    if st.comp_ids.len() >= params.max_tokens {
                        break;
                    }
                    consumed += 1;
                    if st.push_token(tok, config, tokenizer, &params.stop, on_event) {
                        st.finish_reason = "stop";
                        st.stopped = true;
                        hit_stop = true;
                        break;
                    }
                }
                let commit_n = consumed.clamp(1, n_commit);
                if early.is_none() {
                    select(commit_n)?;
                }
                st.accepted_total += commit_n;
                st.slot_tokens.push(draft[0]);
                st.slot_tokens.extend_from_slice(&emitted[..commit_n - 1]);
                if let Some(seen) = st.seen_tokens.as_mut() {
                    seen.extend(&emitted[..commit_n]);
                }
                st.next_tok = emitted[commit_n - 1];
                let n_commit_u32 = u32::try_from(commit_n).unwrap_or(1);
                let prepared = early.map(predraft::Pending::finish).transpose()?;
                let finished = hit_stop || st.comp_ids.len() >= params.max_tokens || is_cancelled();
                if finished || should_yield() {
                    if prepared.is_none() {
                        engine
                            .dflash_commit(n_commit_u32)
                            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
                    }
                    return Ok(if finished {
                        SoloLoopStop::Finished
                    } else {
                        SoloLoopStop::Yielded
                    });
                }
                st.window = next_window;
                st.effective_block = width;
                let (tokens, ms) = if let Some(next) = prepared {
                    next
                } else {
                    job.run(engine)?
                };
                draft = tokens;
                st.draft_ms += ms;
            }
            Ok(SoloLoopStop::Finished)
        });
    }

    // Standard M = 1 Direct Metal 4 decode loop (yieldable at every token boundary).
    let mut step_logits = if fast_greedy {
        Vec::new()
    } else {
        vec![0.0_f32; vocab]
    };
    while st.comp_ids.len() < params.max_tokens {
        if is_cancelled() {
            return Ok(SoloLoopStop::Finished);
        }
        if should_yield() {
            return Ok(SoloLoopStop::Yielded);
        }
        let tv = Instant::now();
        let argmax = engine
            .decode_step(
                &[st.next_tok],
                (!fast_greedy).then_some(step_logits.as_mut_slice()),
            )
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        st.verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
        st.slot_tokens.push(st.next_tok);
        st.verify_steps += 1;
        st.accepted_total += 1;

        let sampled = if fast_greedy {
            argmax[0]
        } else {
            sample_logits(
                &step_logits,
                params.temperature,
                params.top_p,
                params.top_k,
                params.min_p,
                params.presence_penalty,
                st.seen_tokens.as_ref(),
                &[],
                &mut st.rng,
            )
        };
        st.next_tok = sampled;
        if let Some(seen) = st.seen_tokens.as_mut() {
            seen.insert(sampled);
        }
        if st.push_token(sampled, config, tokenizer, &params.stop, on_event) {
            st.finish_reason = "stop";
            st.stopped = true;
            return Ok(SoloLoopStop::Finished);
        }
    }
    Ok(SoloLoopStop::Finished)
}

#[allow(clippy::too_many_arguments)]
fn verify_dflash_block(
    draft: &[u32],
    target: &UnivVerification,
    block_logits: &[f32],
    vocab: usize,
    fast_greedy: bool,
    greedy_penalized: bool,
    params: &UniversalGenParams,
    seen_tokens: Option<&HashSet<u32>>,
    rng: &mut SplitMix64,
    emitted: &mut [u32; 16],
) -> (usize, [u32; 16]) {
    let tree = target.tree_depth != 0;
    let mut path = [0; 16];
    let mut depth = 0;
    loop {
        let k = path[depth] as usize;
        let children = (k + 1..draft.len()).filter(|&i| {
            if tree {
                target.parents[i] as usize == k
            } else {
                i == k + 1
            }
        });
        let token = |i: usize| if tree { target.nodes[i] } else { draft[i] };
        let proposal = children.clone().next().map(token);
        let tok = if fast_greedy {
            target.argmax[k]
        } else if greedy_penalized {
            let row = &block_logits[k * vocab..(k + 1) * vocab];
            argmax_penalized(row, params.presence_penalty, seen_tokens, &emitted[..depth])
        } else {
            let (row, ids) = if target.ids.is_empty() {
                (&block_logits[k * vocab..(k + 1) * vocab], &[][..])
            } else {
                let range = target.offsets[k] as usize..target.offsets[k + 1] as usize;
                (&block_logits[range.clone()], &target.ids[range])
            };
            let mut probs = build_filtered_probs(
                row,
                params.temperature,
                params.top_p,
                params.top_k,
                params.min_p,
                params.presence_penalty,
                seen_tokens,
                &emitted[..depth],
            );
            if !ids.is_empty() {
                for (id, _) in &mut probs {
                    *id = ids[*id as usize];
                }
            }
            if let Some(candidate) = proposal {
                leviathan_spec_accept(&probs, candidate, rng).1
            } else {
                sample_from_probs(&probs, rng)
            }
        };
        emitted[depth] = tok;
        depth += 1;
        // A correction is already a target draw. Follow a matching edge without resampling.
        let Some(child) = children.into_iter().find(|&i| token(i) == tok) else {
            return (depth, path);
        };
        path[depth] = u32::try_from(child).unwrap_or(0);
    }
}

#[cfg(test)]
#[path = "verify_tests.rs"]
mod verify_tests;

/// Samples one token for a batch row using heterogeneous per-row sampling + exact presence penalty.
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn sample_univ_batch_row(
    argmax_tok: u32,
    logits_row: Option<&[f32]>,
    params: &UniversalGenParams,
    seen_tokens: Option<&HashSet<u32>>,
    rng: &mut SplitMix64,
) -> u32 {
    let has_penalty = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
    if params.temperature <= 1e-5 && !has_penalty {
        return argmax_tok;
    }
    let Some(row) = logits_row else {
        return argmax_tok;
    };
    sample_logits(
        row,
        params.temperature,
        params.top_p,
        params.top_k,
        params.min_p,
        params.presence_penalty,
        seen_tokens,
        &[],
        rng,
    )
}
