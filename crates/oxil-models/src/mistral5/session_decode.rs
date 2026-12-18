//! Speculative `MTP depth=3` and `L=1` decode loop for [`Mistral5SessionManager`].

use std::time::Instant;

use crate::ModelError;
use crate::mistral5::hot_pool::{M5HotSlot, Mistral5SessionManager, metal_err};
use crate::mistral5::{
    Mistral5DecodeStats, Mistral5SampleParams, SplitMix64, sample_from_logits, verify_sampled_draft,
};

pub(crate) enum DecodeSlotResult {
    Finished {
        tokens: Vec<u32>,
        stats: Mistral5DecodeStats,
    },
    Yielded {
        next_input_token: u32,
        rng: SplitMix64,
        generated_count: usize,
        stats: Mistral5DecodeStats,
    },
}

impl Mistral5SessionManager {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_slot_locked<F, Y>(
        &self,
        slot: &mut M5HotSlot,
        prompt_len: usize,
        max_tokens: usize,
        sample: Mistral5SampleParams,
        first_argmax: u32,
        first_logits: &[f32],
        total_prefill_ms: f64,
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
        let mut cur_tok = if need_logits {
            sample_from_logits(first_logits, sample, &mut rng)
        } else {
            first_argmax
        };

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
                stats.verify_ms += t_step.elapsed().as_secs_f64() * 1000.0;
                stats.verify_steps += 1;

                let next_tok = if need_logits {
                    sample_from_logits(&logits_buf, sample, &mut rng)
                } else {
                    out.argmax_tokens.first().copied().unwrap_or(eos)
                };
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

        let depth = u32::try_from(self.model.config.mtp_depth.min(3)).unwrap_or(3);
        let mut verify_logits = if need_logits {
            vec![0.0f32; 4 * v]
        } else {
            Vec::new()
        };
        let mut verify_buf = Vec::with_capacity(4);

        while generated.len() < max_tokens {
            let remaining = max_tokens - generated.len();
            let d = depth.min(u32::try_from(remaining.saturating_sub(1)).unwrap_or(depth));
            let t_dr = Instant::now();
            let drafts = if d > 0 {
                eng.mtp_draft(cur_tok, d).map_err(metal_err)?.draft_tokens
            } else {
                Vec::new()
            };
            stats.draft_ms += t_dr.elapsed().as_secs_f64() * 1000.0;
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
            stats.verify_ms += t_vf.elapsed().as_secs_f64() * 1000.0;
            stats.verify_steps += 1;

            let mut accepted_in_verify = 1usize;
            let mut stopped = false;
            let mut next_tok = eos;
            let mut matched_all = true;

            for (i, &cand) in drafts.iter().enumerate() {
                if need_logits {
                    let row = &verify_logits[i * v..(i + 1) * v];
                    match verify_sampled_draft(row, cand, sample, &mut rng) {
                        Ok(()) => {
                            stats.draft_accepted += 1;
                            accepted_in_verify += 1;
                            generated.push(cand);
                            if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                                stopped = true;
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
                        generated.push(cand);
                        if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                            stopped = true;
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

            let t_cm = Instant::now();
            eng.commit_spec(&verify_buf[..accepted_in_verify])
                .map_err(metal_err)?;
            slot.tokens
                .extend_from_slice(&verify_buf[..accepted_in_verify]);
            stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;

            if stopped {
                stats.completion_tokens = generated.len();
                break;
            }

            generated.push(next_tok);
            stats.completion_tokens = generated.len();
            if next_tok == eos || !on_token(next_tok) || generated.len() >= max_tokens {
                break;
            }
            cur_tok = next_tok;
            if should_yield() {
                stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                return Ok(DecodeSlotResult::Yielded {
                    next_input_token: cur_tok,
                    rng,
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
}
