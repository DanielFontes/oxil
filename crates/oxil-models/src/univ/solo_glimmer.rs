//! Glimmer solo sampling, diagnostic replay and explicit speculation overrides.
use super::{
    SoloLoopStop, UnivDecodeState, UnivStreamEvent, UniversalConfig, UniversalGenParams, metal_err,
};
use crate::univ::sample::{
    argmax_penalized, build_filtered_probs, leviathan_spec_accept, sample_from_probs,
};
use crate::{ModelError, Qwen4Tokenizer, SplitMix64};
use oxil_metal::univ::{DirectUnivEngine, UnivVerification};
use std::collections::HashSet;
use std::time::Instant;

#[path = "predraft.rs"]
mod predraft;

#[derive(Debug, Clone, Default)]
pub(super) struct AcceptanceWindow {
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

fn switch(key: &str) -> bool {
    std::env::var_os(key).is_none_or(|value| value == "1")
}

pub(super) fn requested(params: &UniversalGenParams) -> bool {
    let has_penalty = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
    let replay = std::env::var_os("OXIL_UNIV_DFLASH_CHECK").is_some_and(|v| v == "1");
    let overrides = !switch("OXIL_UNIV_DFLASH_TREE")
        || !switch("OXIL_UNIV_DFLASH_ADAPTIVE")
        || !switch("OXIL_UNIV_DFLASH_PREDRAFT")
        || std::env::var_os("OXIL_UNIV_TREE_MIN_CHAIN").is_some();
    replay
        || (switch("OXIL_UNIV_GLIMMER_OPTS")
            && (params.temperature > 1e-5 || has_penalty || overrides))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn run<F, C, Y>(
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
    let has_penalty = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
    let fast_greedy = params.temperature <= 1e-5 && !has_penalty;
    let greedy_penalized = params.temperature <= 1e-5 && has_penalty;
    let vocab = config.vocab_size;

    let block_size = engine.optimal_dflash_block().clamp(2, 16);
    let adaptive = engine.adaptive_dflash_block();
    let enabled = |key| switch("OXIL_UNIV_GLIMMER_OPTS") && switch(key);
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
    engine.vocab_observe(&[st.next_tok]).map_err(metal_err)?;
    let mut draft = engine
        .dflash_draft(st.next_tok, u32::try_from(init_b).unwrap_or(2))
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    st.draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

    predraft::with_worker(engine, enabled("OXIL_UNIV_DFLASH_PREDRAFT"), |worker| {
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
                engine
                    .vocab_observe(&emitted[..n_commit])
                    .map_err(metal_err)?;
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
                engine
                    .vocab_observe(&emitted[..commit_n])
                    .map_err(metal_err)?;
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
    })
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
