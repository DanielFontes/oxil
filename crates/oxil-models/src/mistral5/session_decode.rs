//! Speculative `MTP depth=3` and `L=1` decode loop for [`Mistral5SessionManager`].

use std::sync::OnceLock;
use std::time::Instant;

use crate::ModelError;
use crate::mistral5::hot_pool::{M5HotSlot, Mistral5SessionManager, metal_err};
use crate::mistral5::{
    M5AdaptiveMtp, M5ThinkBudgetGuard, Mistral5DecodeStats, Mistral5SampleParams, SplitMix64,
    sample_from_logits, verify_sampled_draft,
};
use crate::qwen4::prompt_lookup::SuffixLookup;

/// Maximum trailing prompt tokens indexed into Mistral 5's online `SAM` prompt-copy drafter
/// (`< 0.5 ms` build, `~2.5 MB` transient RAM, `0.0 ms` GPU draft cost on code edits / JSON).
const M5_SAM_MAX_SEED_TOKENS: usize = 32_768;

fn m5_sam_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OXIL_M5_SAM").map_or(true, |v| {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        })
    })
}

pub(crate) enum DecodeSlotResult {
    Finished {
        tokens: Vec<u32>,
        stats: Mistral5DecodeStats,
    },
    Yielded {
        next_input_token: u32,
        rng: SplitMix64,
        think_guard: M5ThinkBudgetGuard,
        generated_count: usize,
        stats: Mistral5DecodeStats,
    },
}

/// Minimum thinking tokens required before spending a GDP checkpoint slot at `[/THINK]`.
/// Keeps empty or trivial `<think>` blocks from crowding out the pre-decode `Esc` checkpoint.
const MIN_THINK_CP_TOKENS: usize = 64;

#[inline]
const fn should_capture_think_close_cp(
    allow_checkpoints: bool,
    prompt_len: usize,
    slot_len: usize,
    just_committed_think_close: bool,
    captured_think_close_cp: bool,
) -> bool {
    allow_checkpoints
        && just_committed_think_close
        && !captured_think_close_cp
        && slot_len.saturating_sub(prompt_len) >= MIN_THINK_CP_TOKENS
}

impl Mistral5SessionManager {
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn decode_slot_locked<F, Y>(
        &self,
        slot: &mut M5HotSlot,
        prompt_len: usize,
        max_tokens: usize,
        sample: Mistral5SampleParams,
        first_argmax: u32,
        first_logits: &[f32],
        total_prefill_ms: f64,
        allow_checkpoints: bool,
        on_token: &mut F,
        should_yield: &Y,
    ) -> Result<DecodeSlotResult, ModelError>
    where
        F: FnMut(u32) -> bool,
        Y: Fn() -> bool,
    {
        let mtp = self.model.mtp_enabled();
        let need_logits = sample.temperature > 0.0;
        let mut rng = SplitMix64::new(sample.seed);
        let mut generated = Vec::with_capacity(max_tokens);
        let mut stats = Mistral5DecodeStats {
            prompt_tokens: prompt_len,
            prefill_ms: total_prefill_ms,
            mtp_used: mtp,
            ..Mistral5DecodeStats::default()
        };
        if max_tokens == 0 {
            return Ok(DecodeSlotResult::Finished {
                tokens: generated,
                stats,
            });
        }

        let eos = self.model.tokenizer.eos_id().0;
        let think_open = self
            .model
            .tokenizer
            .special_id("[THINK]")
            .map_or(34, |t| t.0);
        let think_close = self
            .model
            .tokenizer
            .special_id("[/THINK]")
            .map_or(35, |t| t.0);
        let mut captured_think_close_cp = false;
        let mut think_guard = M5ThinkBudgetGuard::new(think_open, think_close, eos, max_tokens);
        let mut cur_tok = if need_logits {
            sample_from_logits(first_logits, sample, &mut rng)
        } else {
            first_argmax
        };
        cur_tok = think_guard.filter_and_observe(cur_tok, 0);

        let t_dec = Instant::now();
        generated.push(cur_tok);
        stats.completion_tokens = 1;
        if cur_tok == eos || !on_token(cur_tok) || generated.len() >= max_tokens {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok(DecodeSlotResult::Finished {
                tokens: generated,
                stats,
            });
        }
        if should_yield() {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok(DecodeSlotResult::Yielded {
                next_input_token: cur_tok,
                rng,
                think_guard,
                generated_count: generated.len(),
                stats,
            });
        }

        let eng = self.model.engine();
        let v = self.model.config.vocab_size;

        if !mtp {
            let mut logits_buf = if need_logits {
                vec![0.0f32; v]
            } else {
                Vec::new()
            };
            while generated.len() < max_tokens {
                let t_step = Instant::now();
                let out = eng
                    .forward(
                        &[cur_tok],
                        need_logits,
                        false,
                        false,
                        false,
                        if need_logits {
                            &mut logits_buf
                        } else {
                            &mut []
                        },
                    )
                    .map_err(metal_err)?;
                slot.tokens.push(cur_tok);
                self.maybe_capture_think_close_checkpoint(
                    slot,
                    allow_checkpoints,
                    prompt_len,
                    cur_tok == think_close,
                    &mut captured_think_close_cp,
                );
                stats.verify_ms += t_step.elapsed().as_secs_f64() * 1000.0;
                stats.verify_steps += 1;

                let next_tok = think_guard.filter_and_observe(
                    if need_logits {
                        sample_from_logits(&logits_buf, sample, &mut rng)
                    } else {
                        out.argmax_tokens.first().copied().unwrap_or(eos)
                    },
                    generated.len(),
                );
                generated.push(next_tok);
                stats.completion_tokens = generated.len();
                if next_tok == eos || !on_token(next_tok) {
                    break;
                }
                cur_tok = next_tok;
                if generated.len() < max_tokens && should_yield() {
                    stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                    return Ok(DecodeSlotResult::Yielded {
                        next_input_token: cur_tok,
                        rng,
                        think_guard,
                        generated_count: generated.len(),
                        stats,
                    });
                }
            }
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok(DecodeSlotResult::Finished {
                tokens: generated,
                stats,
            });
        }

        let mut mtp_gov = M5AdaptiveMtp::new(self.model.config.mtp_depth);
        let mut sam = if m5_sam_enabled() {
            let seed_start = slot.tokens.len().saturating_sub(M5_SAM_MAX_SEED_TOKENS);
            let seed = &slot.tokens[seed_start..];
            let mut s = SuffixLookup::with_capacity(seed.len() + max_tokens.min(4096) + 1);
            for &tok in seed {
                s.extend(tok);
            }
            s.extend(cur_tok);
            Some(s)
        } else {
            None
        };
        let mut verify_logits = if need_logits {
            vec![0.0f32; 4 * v]
        } else {
            Vec::new()
        };
        let mut verify_buf = Vec::with_capacity(4);
        let mut prefetched_drafts: Option<Vec<u32>> = None;
        let mut prefetched_is_sam = false;
        let mut prev_commit_ms = 0.0f64;

        while generated.len() < max_tokens {
            let remaining = max_tokens - generated.len();
            let force_think_l1 =
                allow_checkpoints && !captured_think_close_cp && cur_tok == think_close;
            let d = if force_think_l1 {
                0
            } else {
                mtp_gov.next_depth(remaining)
            };
            if prefetched_drafts.is_none()
                && !force_think_l1
                && remaining > 1
                && let Some(ref mut s) = sam
                && let Some(sam_drafts) = s.try_propose_short(3.min(remaining - 1))
            {
                prefetched_drafts = Some(sam_drafts);
                prefetched_is_sam = true;
                prev_commit_ms = 0.0;
            }
            if d == 0 && prefetched_drafts.is_none() {
                let t_vf = Instant::now();
                let step = eng
                    .forward(
                        &[cur_tok],
                        need_logits,
                        false,
                        false,
                        true,
                        if need_logits {
                            &mut verify_logits[..v]
                        } else {
                            &mut []
                        },
                    )
                    .map_err(metal_err)?;
                slot.tokens.push(cur_tok);
                self.maybe_capture_think_close_checkpoint(
                    slot,
                    allow_checkpoints,
                    prompt_len,
                    cur_tok == think_close,
                    &mut captured_think_close_cp,
                );
                let l1_ms = t_vf.elapsed().as_secs_f64() * 1000.0;
                stats.verify_ms += l1_ms;
                stats.verify_steps += 1;
                if !force_think_l1 {
                    mtp_gov.observe(0, 0, 0, l1_ms);
                }
                prev_commit_ms = 0.0;

                let next_tok = think_guard.filter_and_observe(
                    if need_logits {
                        sample_from_logits(&verify_logits[..v], sample, &mut rng)
                    } else {
                        step.argmax_tokens.first().copied().unwrap_or(eos)
                    },
                    generated.len(),
                );
                generated.push(next_tok);
                stats.completion_tokens = generated.len();
                if let Some(ref mut s) = sam {
                    s.extend(next_tok);
                }
                if next_tok == eos || !on_token(next_tok) || generated.len() >= max_tokens {
                    break;
                }
                cur_tok = next_tok;
                if should_yield() {
                    stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                    return Ok(DecodeSlotResult::Yielded {
                        next_input_token: cur_tok,
                        rng,
                        think_guard,
                        generated_count: generated.len(),
                        stats,
                    });
                }
                continue;
            }

            let mut draft_ms_step = 0.0f64;
            let used_sam = prefetched_drafts.is_some() && prefetched_is_sam;
            let drafts = if let Some(mut pf) = prefetched_drafts.take() {
                let cap = if used_sam {
                    3.min(remaining.saturating_sub(1))
                } else {
                    d as usize
                };
                if pf.len() > cap {
                    pf.truncate(cap);
                }
                pf
            } else if d > 0 {
                let t_dr = Instant::now();
                let dr = eng.mtp_draft(cur_tok, d).map_err(metal_err)?.draft_tokens;
                draft_ms_step = t_dr.elapsed().as_secs_f64() * 1000.0;
                stats.draft_ms += draft_ms_step;
                dr
            } else {
                Vec::new()
            };
            stats.draft_proposed += drafts.len();

            verify_buf.clear();
            verify_buf.push(cur_tok);
            verify_buf.extend_from_slice(&drafts);
            let l_len = verify_buf.len();

            let t_vf = Instant::now();
            let step = eng
                .forward(
                    &verify_buf,
                    false,
                    need_logits,
                    true,
                    false,
                    if need_logits {
                        &mut verify_logits[..l_len * v]
                    } else {
                        &mut []
                    },
                )
                .map_err(metal_err)?;
            let vf_ms = t_vf.elapsed().as_secs_f64() * 1000.0;
            stats.verify_ms += vf_ms;
            stats.verify_steps += 1;

            let mut accepted_in_verify = 1usize;
            let mut stopped = false;
            let mut next_tok = eos;
            let mut matched_all = true;

            for (i, &cand) in drafts.iter().enumerate() {
                if let Some(close_tok) = think_guard.force_close_if_needed(cand, generated.len()) {
                    next_tok = close_tok;
                    matched_all = false;
                    break;
                }
                if need_logits {
                    let row = &verify_logits[i * v..(i + 1) * v];
                    match verify_sampled_draft(row, cand, sample, &mut rng) {
                        Ok(()) => {
                            stats.draft_accepted += 1;
                            accepted_in_verify += 1;
                            think_guard.observe(cand);
                            generated.push(cand);
                            if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                                stopped = true;
                                matched_all = false;
                                break;
                            }
                            if cand == think_close && allow_checkpoints && !captured_think_close_cp
                            {
                                let next_row = &verify_logits[(i + 1) * v..(i + 2) * v];
                                next_tok = sample_from_logits(next_row, sample, &mut rng);
                                matched_all = false;
                                break;
                            }
                        }
                        Err(correction) => {
                            next_tok = correction;
                            matched_all = false;
                            break;
                        }
                    }
                } else {
                    let tgt = step.argmax_tokens.get(i).copied().unwrap_or(eos);
                    if tgt == cand {
                        stats.draft_accepted += 1;
                        accepted_in_verify += 1;
                        think_guard.observe(cand);
                        generated.push(cand);
                        if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                            stopped = true;
                            matched_all = false;
                            break;
                        }
                        if cand == think_close && allow_checkpoints && !captured_think_close_cp {
                            next_tok = step.argmax_tokens.get(i + 1).copied().unwrap_or(eos);
                            matched_all = false;
                            break;
                        }
                    } else {
                        next_tok = tgt;
                        matched_all = false;
                        break;
                    }
                }
            }

            if matched_all {
                let last_idx = drafts.len();
                next_tok = if need_logits {
                    let row = &verify_logits[last_idx * v..(last_idx + 1) * v];
                    sample_from_logits(row, sample, &mut rng)
                } else {
                    step.argmax_tokens.get(last_idx).copied().unwrap_or(eos)
                };
            }

            let accepted_drafts = accepted_in_verify.saturating_sub(1);
            if used_sam {
                if let Some(ref mut s) = sam {
                    s.observe_outcome_short(accepted_drafts, drafts.len(), need_logits);
                }
            } else {
                let used_d = u32::try_from(drafts.len()).unwrap_or(0);
                mtp_gov.observe(
                    used_d,
                    drafts.len(),
                    accepted_drafts,
                    draft_ms_step + vf_ms + prev_commit_ms,
                );
            }

            let committed_slice = &verify_buf[..accepted_in_verify];
            let just_committed_think_close = committed_slice.last() == Some(&think_close);
            slot.tokens.extend_from_slice(committed_slice);
            if let Some(ref mut s) = sam {
                for &tok in &committed_slice[1..] {
                    s.extend(tok);
                }
            }
            if stopped {
                let t_cm = Instant::now();
                eng.commit_spec(committed_slice).map_err(metal_err)?;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
                self.maybe_capture_think_close_checkpoint(
                    slot,
                    allow_checkpoints,
                    prompt_len,
                    just_committed_think_close,
                    &mut captured_think_close_cp,
                );
                stats.completion_tokens = generated.len();
                break;
            }

            next_tok = think_guard.filter_and_observe(next_tok, generated.len());
            generated.push(next_tok);
            stats.completion_tokens = generated.len();
            if let Some(ref mut s) = sam {
                s.extend(next_tok);
            }
            let stop_after_next =
                next_tok == eos || !on_token(next_tok) || generated.len() >= max_tokens;
            let yield_now = !stop_after_next && should_yield();
            let hold_for_think_cp = allow_checkpoints
                && !captured_think_close_cp
                && (just_committed_think_close || next_tok == think_close);
            let sam_next = if stop_after_next || yield_now || hold_for_think_cp {
                None
            } else {
                let rem_after = max_tokens - generated.len();
                if rem_after > 1 {
                    sam.as_mut()
                        .and_then(|s| s.try_propose_short(3.min(rem_after - 1)))
                } else {
                    None
                }
            };
            let next_d = if stop_after_next || yield_now || hold_for_think_cp || sam_next.is_some()
            {
                0
            } else {
                mtp_gov.next_depth(max_tokens - generated.len())
            };

            let t_cm = Instant::now();
            if let Some(sam_drafts) = sam_next {
                eng.commit_spec(committed_slice).map_err(metal_err)?;
                prefetched_drafts = Some(sam_drafts);
                prefetched_is_sam = true;
                prev_commit_ms = 0.0;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            } else if next_d > 0 {
                let fused = eng
                    .commit_spec_and_mtp_draft(committed_slice, next_tok, next_d)
                    .map_err(metal_err)?;
                prefetched_drafts = Some(fused.draft_tokens);
                prefetched_is_sam = false;
                prev_commit_ms = t_cm.elapsed().as_secs_f64() * 1000.0;
                stats.commit_ms += prev_commit_ms;
            } else {
                eng.commit_spec(committed_slice).map_err(metal_err)?;
                prefetched_is_sam = false;
                prev_commit_ms = 0.0;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            }
            self.maybe_capture_think_close_checkpoint(
                slot,
                allow_checkpoints,
                prompt_len,
                just_committed_think_close,
                &mut captured_think_close_cp,
            );

            if stop_after_next {
                break;
            }
            cur_tok = next_tok;
            if yield_now {
                stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                return Ok(DecodeSlotResult::Yielded {
                    next_input_token: cur_tok,
                    rng,
                    think_guard,
                    generated_count: generated.len(),
                    stats,
                });
            }
        }

        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok(DecodeSlotResult::Finished {
            tokens: generated,
            stats,
        })
    }

    fn maybe_capture_think_close_checkpoint(
        &self,
        slot: &mut M5HotSlot,
        allow_checkpoints: bool,
        prompt_len: usize,
        just_committed_think_close: bool,
        captured_think_close_cp: &mut bool,
    ) {
        let len = slot.tokens.len();
        if !should_capture_think_close_cp(
            allow_checkpoints,
            prompt_len,
            len,
            just_committed_think_close,
            *captured_think_close_cp,
        ) {
            return;
        }
        if let Ok(gdp_bytes) = self.capture_gdp_snapshot(slot.slot_id) {
            self.push_live_checkpoint(slot, len, gdp_bytes);
            *captured_think_close_cp = true;
        }
    }

    pub(crate) fn capture_gdp_snapshot(&self, slot_id: u32) -> Result<Vec<u8>, ModelError> {
        let sz = usize::try_from(self.layout.gdp_snapshot_bytes)
            .map_err(|_| ModelError::InvalidShape("gdp snapshot size overflow".into()))?;
        let mut buf = vec![0u8; sz];
        self.model
            .engine()
            .snapshot_gdp(slot_id, &mut buf)
            .map_err(metal_err)?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::{MIN_THINK_CP_TOKENS, should_capture_think_close_cp};

    #[test]
    fn decode_checkpoint_triggers_once_at_non_trivial_think_close() {
        let start = 16_568usize;
        let short = start + MIN_THINK_CP_TOKENS - 1;
        let long = start + MIN_THINK_CP_TOKENS;
        assert!(!should_capture_think_close_cp(
            false, start, long, true, false
        ));
        assert!(!should_capture_think_close_cp(
            true, start, short, true, false
        ));
        assert!(!should_capture_think_close_cp(
            true, start, long, false, false
        ));
        assert!(should_capture_think_close_cp(
            true, start, long, true, false
        ));
        assert!(!should_capture_think_close_cp(
            true, start, long, true, true
        ));
    }
}
