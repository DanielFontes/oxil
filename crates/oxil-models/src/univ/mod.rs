//! Pure Direct Metal 4 Universal Transformer (`Muse Glimmer`, `Llama`, `Qwen2/3`, `Gemma2/3`, `Mistral`)
//! with optional lossless `DFlash2` (`L <= 16`) speculative decoding and `HotSession` prefix reuse.

mod loader;
mod spec;
mod template;

use std::path::Path;
use std::time::Instant;

use oxil_backend::TokenId;
use oxil_metal::univ::DirectUnivEngine;
use serde_json::Value;

use crate::{
    ChatMessage, ModelError, Qwen4Tokenizer, ReasoningEffort, SplitMix64, Utf8StreamDecoder,
};

pub use spec::{UnivDFlashConfig, UnivFamily, UnivLayerSchedule, UniversalConfig};
pub use template::{
    UnivParsedCompletion, parse_atem_blocks, parse_glimmer_completion, render_universal_prompt,
};

/// Sampling & generation parameters for [`UniversalModel`].
#[derive(Debug, Clone)]
pub struct UniversalGenParams {
    /// Maximum generated tokens.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// Nucleus `top_p` (`0.0..=1.0`).
    pub top_p: f32,
    /// Top-K candidate truncation (`0` = disabled).
    pub top_k: usize,
    /// Min-P probability threshold (`0.0` = disabled).
    pub min_p: f32,
    /// Optional RNG seed for reproducible sampling.
    pub seed: Option<u64>,
    /// Reasoning effort (`off`, `low`, `high`, `xhigh`).
    pub reasoning_effort: ReasoningEffort,
    /// Whether thinking/reasoning is enabled.
    pub enable_thinking: bool,
    /// Optional stop sequences.
    pub stop: Vec<String>,
}

/// Real-time streaming event emitted per token/chunk from [`UniversalModel::generate_streaming`].
#[derive(Debug, Clone)]
pub enum UnivStreamEvent {
    /// Visible assistant text delta.
    Content(String),
    /// Reasoning / thinking text delta (`to=self` on Muse Glimmer).
    Reasoning(String),
}

/// Completion statistics returned by [`UniversalModel::generate_streaming`].
#[derive(Debug, Clone)]
pub struct UniversalGenOutcome {
    /// Parsed final completion (`content`, `reasoning`, `tool_calls`).
    pub parsed: UnivParsedCompletion,
    /// Raw completion token IDs generated (excluding EOS).
    pub completion_token_ids: Vec<u32>,
    /// Total prompt tokens.
    pub prompt_tokens: usize,
    /// Prompt tokens reused from `HotSession` KV cache.
    pub cached_tokens: usize,
    /// Number of completion tokens generated.
    pub completion_tokens: usize,
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Decode throughput in tokens/sec.
    pub decode_tok_s: f64,
    /// Average accepted tokens per target verify step (`1.0` without DFlash2).
    pub mean_accept_len: f64,
    /// Total time spent in `DFlash2` draft + fused commit-and-draft (ms).
    pub draft_ms: f64,
    /// Total time spent in target forward verify / decode steps (ms).
    pub verify_ms: f64,
    /// Number of target decode/verify forward steps executed.
    pub verify_steps: usize,
    /// Effective `DFlash2` draft block size (`1` when disabled).
    pub block_size: usize,
    /// Stop reason (`"stop"`, `"length"`, or `"tool_calls"`).
    pub finish_reason: &'static str,
    /// Live KV cache footprint in bytes.
    pub kv_cache_bytes: u64,
}

/// Loaded Pure Direct Metal 4 Universal Transformer model + tokenizer + `HotSession` KV state.
pub struct UniversalModel {
    /// Parsed model configuration.
    pub config: UniversalConfig,
    /// Pure-Rust tokenizer loaded from `tokenizer.json`.
    pub tokenizer: Qwen4Tokenizer,
    /// Direct Metal 4 GPU engine (zero `libmlx`).
    engine: DirectUnivEngine,
    /// Active KV quantization mode label (`"tq4"` or `"bf16"`).
    kv_mode_label: &'static str,
    /// Exact load time in seconds.
    load_secs: f64,
    /// Token IDs currently resident in `engine`'s KV cache for `HotSession` prefix reuse.
    cached_tokens: Vec<u32>,
}

impl UniversalModel {
    /// Loads a Universal Transformer checkpoint (and optional companion `DFlash2` drafter) directly
    /// onto Apple Silicon Metal 3.1/3.2/4.0 with zero `libmlx` dependencies.
    pub fn load(
        model_dir: &Path,
        dflash_dir: Option<&Path>,
        kv_tq4: bool,
    ) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let config = UniversalConfig::from_dir(model_dir)?;
        let tokenizer = Qwen4Tokenizer::load(model_dir)?;
        let kv_mode = u32::from(kv_tq4);
        let init_desc = loader::build_univ_init_desc(model_dir, &config, dflash_dir, kv_mode)?;
        let engine = DirectUnivEngine::create(&init_desc)
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        Ok(Self {
            config,
            tokenizer,
            engine,
            kv_mode_label: if kv_tq4 { "tq4" } else { "bf16" },
            load_secs: t0.elapsed().as_secs_f64(),
            cached_tokens: Vec::new(),
        })
    }

    /// Returns whether a companion `DFlash2` drafter is active.
    #[must_use]
    pub const fn dflash_loaded(&self) -> bool {
        self.engine.has_dflash()
    }

    /// Returns active KV cache mode string (`"tq4"` or `"bf16"`).
    #[must_use]
    pub const fn kv_mode_label(&self) -> &'static str {
        self.kv_mode_label
    }

    /// Returns model load duration in seconds.
    #[must_use]
    pub const fn load_secs(&self) -> f64 {
        self.load_secs
    }

    /// Returns active Metal backend tag (`"direct-metal4"` or `"direct-metal3"`).
    #[must_use]
    pub fn decode_backend_tag() -> &'static str {
        if oxil_metal::probe_caps().has_metal4_queue {
            "direct-metal4"
        } else {
            "direct-metal3"
        }
    }

    /// Current allocated KV cache footprint in bytes.
    #[must_use]
    pub fn kv_cache_bytes(&self) -> u64 {
        self.engine.kv_bytes().unwrap_or(0)
    }

    /// Resets the live KV cache completely.
    pub fn reset_cache(&mut self) {
        let _ = self.engine.reset();
        self.cached_tokens.clear();
    }

    /// Encodes a multi-turn conversation using the model's exact family chat template.
    #[must_use]
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
        effort: ReasoningEffort,
        enable_thinking: bool,
    ) -> (Vec<u32>, bool) {
        let has_tools = tools.is_some_and(|t| !t.is_empty());
        let prefilled_user =
            self.config.family == UnivFamily::MuseGlimmer && !enable_thinking && !has_tools;
        let prompt =
            render_universal_prompt(self.config.family, messages, tools, effort, enable_thinking);
        let ids: Vec<u32> = self
            .tokenizer
            .encode_segment(&prompt, true)
            .into_iter()
            .map(|t| t.0)
            .collect();
        (ids, prefilled_user)
    }

    /// Generates a response with `HotSession` prefix reuse, optional `DFlash2` lossless
    /// speculative decoding, and real-time streaming deltas.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn generate_streaming<F>(
        &mut self,
        prompt_ids: &[u32],
        prefilled_user: bool,
        params: &UniversalGenParams,
        mut on_event: F,
    ) -> Result<UniversalGenOutcome, ModelError>
    where
        F: FnMut(UnivStreamEvent),
    {
        if prompt_ids.is_empty() {
            return Err(ModelError::InvalidShape("empty prompt_ids".into()));
        }
        let t_start = Instant::now();

        // 1. HotSession prefix reuse: find longest common prefix with cached KV tokens,
        // keeping at least 1 token to prefill so we obtain the first next-token logits.
        let lcp = longest_common_prefix(&self.cached_tokens, prompt_ids)
            .min(prompt_ids.len().saturating_sub(1));
        if lcp == 0 {
            self.engine
                .reset()
                .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
            self.cached_tokens.clear();
        } else if lcp < self.cached_tokens.len() {
            self.engine
                .truncate(u32::try_from(lcp).unwrap_or(u32::MAX))
                .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
            let actual_pos = self.engine.kv_pos().unwrap_or(0) as usize;
            self.cached_tokens.truncate(actual_pos);
        }
        let reuse_len = self
            .cached_tokens
            .len()
            .min(prompt_ids.len().saturating_sub(1));
        let suffix = &prompt_ids[reuse_len..];

        let greedy = params.temperature <= 1e-5;
        let vocab = self.config.vocab_size;
        let mut logits_buf = if greedy {
            Vec::new()
        } else {
            vec![0.0_f32; vocab]
        };
        let mut rng = SplitMix64::new(params.seed.unwrap_or_else(seed_from_clock));

        let first_greedy = self
            .engine
            .prefill(suffix, (!greedy).then_some(logits_buf.as_mut_slice()))
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        self.cached_tokens.clear();
        self.cached_tokens.extend_from_slice(prompt_ids);

        let first_tok = if greedy {
            first_greedy
        } else {
            sample_logits(
                &logits_buf,
                params.temperature,
                params.top_p,
                params.top_k,
                params.min_p,
                &mut rng,
            )
        };
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let t_decode = Instant::now();

        let mut raw_text = String::new();
        let mut comp_ids: Vec<u32> = Vec::with_capacity(params.max_tokens.min(4096));
        let mut utf8 = Utf8StreamDecoder::new();
        let mut stream_router = GlimmerStreamRouter::new(
            self.config.family == UnivFamily::MuseGlimmer,
            prefilled_user,
        );
        let mut finish_reason: &'static str = "length";
        let mut verify_steps = 0usize;
        let mut accepted_total = 0usize;
        let mut draft_ms = 0.0_f64;
        let mut verify_ms = 0.0_f64;
        let mut effective_block = 1usize;

        let eos_ids = &self.config.eos_token_ids;
        let tokenizer = &self.tokenizer;
        let mut push_token = |tok: u32,
                              raw_text: &mut String,
                              comp_ids: &mut Vec<u32>,
                              utf8: &mut Utf8StreamDecoder,
                              router: &mut GlimmerStreamRouter|
         -> bool {
            if eos_ids.contains(&tok) {
                return true;
            }
            comp_ids.push(tok);
            let piece = utf8.push_bytes(tokenizer.token_bytes(TokenId(tok)));
            if !piece.is_empty() {
                raw_text.push_str(&piece);
                router.push(&piece, &mut on_event);
            }
            !params.stop.is_empty()
                && params
                    .stop
                    .iter()
                    .any(|s| !s.is_empty() && raw_text.ends_with(s))
        };

        let mut next_tok = first_tok;
        if params.max_tokens > 0 {
            let stopped = push_token(
                next_tok,
                &mut raw_text,
                &mut comp_ids,
                &mut utf8,
                &mut stream_router,
            );
            if stopped {
                finish_reason = "stop";
            } else if comp_ids.len() < params.max_tokens && self.engine.has_dflash() {
                // Lossless DFlash-2 speculative loop (`L <= 16`) for BOTH greedy (`temp=0`)
                // and sampled decode (`temp>0` via exact Leviathan rejection sampling, KL = 0.0),
                // using hardware-optimal block size + fused 1-CB `dflash_commit_and_draft`!
                let block_size = self.engine.optimal_dflash_block().clamp(2, 16);
                effective_block = block_size;
                let mut block_logits = if greedy {
                    Vec::new()
                } else {
                    vec![0.0_f32; block_size * vocab]
                };
                let rem0 = params.max_tokens - comp_ids.len();
                let init_b = block_size.min(rem0 + 1).max(2);
                let td0 = Instant::now();
                let mut draft = self
                    .engine
                    .dflash_draft(next_tok, u32::try_from(init_b).unwrap_or(2))
                    .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
                draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

                while comp_ids.len() < params.max_tokens {
                    let cur_len = draft.len();
                    let tv = Instant::now();
                    let target_argmax = self
                        .engine
                        .decode_step(
                            &draft,
                            (!greedy).then(|| &mut block_logits[..cur_len * vocab]),
                        )
                        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
                    verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                    verify_steps += 1;

                    let mut emitted = [0u32; 16];
                    let n_commit: usize;
                    if greedy {
                        let mut n_match = 0usize;
                        while n_match + 1 < cur_len && target_argmax[n_match] == draft[n_match + 1]
                        {
                            n_match += 1;
                        }
                        n_commit = n_match + 1;
                        emitted[..n_commit].copy_from_slice(&target_argmax[..n_commit]);
                    } else {
                        let mut nc = 0usize;
                        let mut rejected = false;
                        for k in 0..(cur_len - 1) {
                            let row = &block_logits[k * vocab..(k + 1) * vocab];
                            let probs = build_filtered_probs(
                                row,
                                params.temperature,
                                params.top_p,
                                params.top_k,
                                params.min_p,
                            );
                            let (accepted, tok) =
                                leviathan_spec_accept(&probs, draft[k + 1], &mut rng);
                            emitted[nc] = tok;
                            nc += 1;
                            if !accepted {
                                rejected = true;
                                break;
                            }
                        }
                        if !rejected {
                            let last_row = &block_logits[(cur_len - 1) * vocab..cur_len * vocab];
                            let probs = build_filtered_probs(
                                last_row,
                                params.temperature,
                                params.top_p,
                                params.top_k,
                                params.min_p,
                            );
                            emitted[nc] = sample_from_probs(&probs, &mut rng);
                            nc += 1;
                        }
                        n_commit = nc;
                    }
                    accepted_total += n_commit;
                    self.cached_tokens.extend_from_slice(&draft[..n_commit]);

                    let mut hit_stop = false;
                    for &tok in &emitted[..n_commit] {
                        if comp_ids.len() >= params.max_tokens {
                            break;
                        }
                        if push_token(
                            tok,
                            &mut raw_text,
                            &mut comp_ids,
                            &mut utf8,
                            &mut stream_router,
                        ) {
                            finish_reason = "stop";
                            hit_stop = true;
                            break;
                        }
                    }
                    next_tok = emitted[n_commit - 1];
                    let n_commit_u32 = u32::try_from(n_commit).unwrap_or(1);
                    if hit_stop || comp_ids.len() >= params.max_tokens {
                        self.engine
                            .dflash_commit(n_commit_u32)
                            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
                        break;
                    }
                    let rem = params.max_tokens - comp_ids.len();
                    let next_b = block_size.min(rem + 1).max(2);
                    let td = Instant::now();
                    draft = self
                        .engine
                        .dflash_commit_and_draft(
                            n_commit_u32,
                            next_tok,
                            u32::try_from(next_b).unwrap_or(2),
                        )
                        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
                    draft_ms += td.elapsed().as_secs_f64() * 1000.0;
                }
            } else {
                // Standard M=1 Direct Metal 4 decode loop (greedy or sampled).
                let mut step_logits = if greedy {
                    Vec::new()
                } else {
                    vec![0.0_f32; vocab]
                };
                while comp_ids.len() < params.max_tokens {
                    let tv = Instant::now();
                    let argmax = self
                        .engine
                        .decode_step(&[next_tok], (!greedy).then_some(step_logits.as_mut_slice()))
                        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
                    verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                    if self.engine.has_dflash() {
                        let _ = self.engine.dflash_commit(1);
                    }
                    self.cached_tokens.push(next_tok);
                    verify_steps += 1;
                    accepted_total += 1;

                    next_tok = if greedy {
                        argmax[0]
                    } else {
                        sample_logits(
                            &step_logits,
                            params.temperature,
                            params.top_p,
                            params.top_k,
                            params.min_p,
                            &mut rng,
                        )
                    };
                    if push_token(
                        next_tok,
                        &mut raw_text,
                        &mut comp_ids,
                        &mut utf8,
                        &mut stream_router,
                    ) {
                        finish_reason = "stop";
                        break;
                    }
                }
            }
        }

        let tail = utf8.finish();
        if !tail.is_empty() {
            raw_text.push_str(&tail);
            stream_router.push(&tail, &mut on_event);
        }
        stream_router.flush(&mut on_event);

        let decode_secs = t_decode.elapsed().as_secs_f64();
        let gen_after_first = comp_ids.len().saturating_sub(1);
        let decode_tok_s = if decode_secs > 1e-4 && gen_after_first > 0 {
            gen_after_first as f64 / decode_secs
        } else {
            0.0
        };
        let mean_accept_len = if verify_steps > 0 {
            accepted_total as f64 / verify_steps as f64
        } else {
            1.0
        };

        let parsed = if self.config.family == UnivFamily::MuseGlimmer {
            parse_glimmer_completion(&raw_text, prefilled_user)
        } else {
            UnivParsedCompletion {
                content: raw_text,
                reasoning: String::new(),
                tool_calls: Vec::new(),
            }
        };
        if !parsed.tool_calls.is_empty() {
            finish_reason = "tool_calls";
        }

        Ok(UniversalGenOutcome {
            parsed,
            completion_tokens: comp_ids.len(),
            completion_token_ids: comp_ids,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: reuse_len,
            ttft_ms,
            decode_tok_s,
            mean_accept_len,
            draft_ms,
            verify_ms,
            verify_steps,
            block_size: effective_block,
            finish_reason,
            kv_cache_bytes: self.kv_cache_bytes(),
        })
    }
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
struct GlimmerStreamRouter {
    is_glimmer: bool,
    state: GlimmerRouteState,
    pending: String,
}

impl GlimmerStreamRouter {
    fn new(is_glimmer: bool, prefilled_user: bool) -> Self {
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

    fn push<F: FnMut(UnivStreamEvent)>(&mut self, piece: &str, on_event: &mut F) {
        if !self.is_glimmer {
            on_event(UnivStreamEvent::Content(piece.to_owned()));
            return;
        }
        self.pending.push_str(piece);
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
            // Keep up to 24 bytes buffered so partial `<|eom|>` / `<atem:function_calls>` never leak.
            if self.pending.len() > 24 {
                let mut cut = self.pending.len() - 24;
                while cut > 0 && !self.pending.is_char_boundary(cut) {
                    cut -= 1;
                }
                if cut > 0 {
                    let chunk = self.pending[..cut].to_owned();
                    self.pending.drain(..cut);
                    self.emit_body(&chunk, on_event);
                }
            }
            break;
        }
    }

    fn flush<F: FnMut(UnivStreamEvent)>(&mut self, on_event: &mut F) {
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

fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn seed_from_clock() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(42, |d| d.as_secs() ^ u64::from(d.subsec_nanos()))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn build_filtered_probs(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
) -> Vec<(u32, f32)> {
    if logits.is_empty() {
        return Vec::new();
    }
    let temp = temperature.max(1e-5);
    let inv_t = 1.0 / temp;
    let max_raw = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let thresh_raw = max_raw - 18.0 * temp;
    let mut cands: Vec<(u32, f32)> =
        Vec::with_capacity(if top_k > 0 { top_k.min(256) } else { 256 });
    for (idx, &v) in logits.iter().enumerate() {
        if v >= thresh_raw {
            cands.push((idx as u32, ((v - max_raw) * inv_t).exp()));
        }
    }
    if cands.is_empty() {
        return vec![(0, 1.0)];
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && cands.len() > top_k {
        cands.truncate(top_k);
    }
    if min_p > 0.0 && !cands.is_empty() {
        let cutoff = cands[0].1 * min_p;
        cands.retain(|&(_, p)| p >= cutoff);
    }
    let sum_all: f32 = cands.iter().map(|&(_, p)| p).sum();
    if top_p > 0.0 && top_p < 1.0 && sum_all > 0.0 {
        let mut cum = 0.0_f32;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            cum += p / sum_all;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }
    let total: f32 = cands.iter().map(|&(_, p)| p).sum();
    if total > 0.0 {
        let inv_tot = 1.0 / total;
        for (_, p) in &mut cands {
            *p *= inv_tot;
        }
    }
    cands
}

fn sample_from_probs(probs: &[(u32, f32)], rng: &mut SplitMix64) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let target = rng.next_f32();
    let mut acc = 0.0_f32;
    for &(id, p) in probs {
        acc += p;
        if acc >= target {
            return id;
        }
    }
    probs.last().map_or(0, |&(id, _)| id)
}

/// Exact Leviathan et al. lossless speculative acceptance for a deterministic proposal
/// `q(x) = 1[x == draft_tok]` against normalized target distribution `probs` (`KL = 0.0`).
fn leviathan_spec_accept(
    probs: &[(u32, f32)],
    draft_tok: u32,
    rng: &mut SplitMix64,
) -> (bool, u32) {
    let p_d = probs
        .iter()
        .find(|&&(id, _)| id == draft_tok)
        .map_or(0.0_f32, |&(_, p)| p);
    if p_d >= 1.0 - 1e-7 || rng.next_f32() < p_d {
        return (true, draft_tok);
    }
    let rem_total: f32 = probs
        .iter()
        .filter(|&&(id, _)| id != draft_tok)
        .map(|&(_, p)| p)
        .sum();
    if rem_total <= 0.0 {
        return (true, draft_tok);
    }
    let target = rng.next_f32() * rem_total;
    let mut acc = 0.0_f32;
    let mut last_other = draft_tok;
    for &(id, p) in probs {
        if id == draft_tok {
            continue;
        }
        last_other = id;
        acc += p;
        if acc >= target {
            return (false, id);
        }
    }
    (false, last_other)
}

fn sample_logits(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    rng: &mut SplitMix64,
) -> u32 {
    let probs = build_filtered_probs(logits, temperature, top_p, top_k, min_p);
    sample_from_probs(&probs, rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leviathan_sampled_spec_is_exact_zero_kl() {
        let probs = vec![(0u32, 0.55_f32), (1u32, 0.30_f32), (2u32, 0.15_f32)];
        // Test high-prob draft, low-prob draft, and out-of-support (pruned) draft.
        for draft_tok in [0u32, 2u32, 99u32] {
            let mut rng = SplitMix64::new(12345 + u64::from(draft_tok));
            let mut counts = [0u32; 3];
            let n = 120_000u32;
            for _ in 0..n {
                let (_, tok) = leviathan_spec_accept(&probs, draft_tok, &mut rng);
                counts[tok as usize] += 1;
            }
            for &(id, expected) in &probs {
                let observed = f64::from(counts[id as usize]) / f64::from(n);
                assert!(
                    (observed - f64::from(expected)).abs() < 0.006,
                    "draft={draft_tok} id={id}: expected={expected} observed={observed}"
                );
            }
        }
    }
}
