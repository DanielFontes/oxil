//! `DFlash2` low-rank bilinear `CandidateSelector` scoring adjacent proposal transitions.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape, TokenId};

use crate::ModelError;
use crate::qwen4::dflash_config::DFlashConfig;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::spec_tree::{
    DEPTH_DISCOUNT, SpecTreePlan, additive_spec_tree_enabled, build_additive_greedy_tree,
    build_best_greedy_tree, choose_dynamic_k,
};
use crate::weights::{LinearWeights, WeightStore};

/// Selected draft path and per-slot proposal distribution (for lossless stochastic verification).
#[derive(Debug, Clone)]
pub(super) struct SelectedDraftPath {
    /// Draft proposal token IDs (`num_proposals = block_size - 1`).
    pub(super) tokens: Vec<TokenId>,
    /// Sorted unary top-`K` candidate IDs per proposal slot `[num_proposals][top_k]`.
    pub(super) candidate_ids: Vec<Vec<u32>>,
    /// Proposal probability distribution over `candidate_ids[slot]` (`one-hot` in greedy mode).
    pub(super) q_rows: Vec<Vec<f32>>,
    /// Optional 100% lossless adaptive 2-branch greedy verification tree (`L <= 8`).
    pub(super) greedy_tree: Option<SpecTreePlan>,
    /// Optional non-truncating additive 2-branch greedy tree (`L = 9..=12`, full 7-token trunk).
    pub(super) additive_tree: Option<SpecTreePlan>,
    /// MoE-aware lossless dynamic draft depth `k* in 2..=num_proposals`.
    pub(super) dynamic_k: usize,
}

/// Low-rank bilinear `CandidateSelector` walking a coherent continuation path across block slots.
pub(super) struct CandidateSelector {
    pub(super) rank: usize,
    pub(super) top_k: usize,
    pub(super) output_multiplier: f32,
    pub(super) softcap: Option<f32>,
    pub(super) hidden_projection: LinearWeights,
    pub(super) predecessor_codebook: Tensor,
    pub(super) successor_codebook: Tensor,
}

impl CandidateSelector {
    pub(super) fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        cfg: &DFlashConfig,
    ) -> Result<Self, ModelError> {
        let hp_w = store.take_tensor("candidate_selector.hidden_projection.weight")?;
        let pred = store.take_tensor("candidate_selector.predecessor_codebook")?;
        let succ = store.take_tensor("candidate_selector.successor_codebook")?;
        let mut ev = backend.eval_batch();
        ev.push(&hp_w);
        ev.push(&pred);
        ev.push(&succ);
        ev.eval()?;
        Ok(Self {
            rank: cfg.selector_rank,
            top_k: cfg.selector_top_k,
            output_multiplier: cfg.output_multiplier,
            softcap: cfg.final_logit_softcapping,
            hidden_projection: LinearWeights::Dense(hp_w),
            predecessor_codebook: pred,
            successor_codebook: succ,
        })
    }

    /// Scores unary top-`K` candidates from `logits [1, S, V]` and `hs [1, S, H]` and walks
    /// either a greedy (`temp <= 0.0`) or exact stochastic path (`uniforms[0..S]` in `[0, 1)`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_path(
        &self,
        backend: &MlxBackend,
        logits: &Tensor,
        hs: &Tensor,
        anchor: TokenId,
        temperature: f32,
        uniforms: &[f32],
        vocab_prefix: i32,
        vocab_tail_start: i32,
    ) -> Result<SelectedDraftPath, ModelError> {
        let slots = hs.shape().get(1).copied().unwrap_or(0);
        let vocab = logits.shape().get(2).copied().unwrap_or(0);
        if slots == 0 {
            return Err(ModelError::InvalidShape(
                "selector slots must be > 0".into(),
            ));
        }

        // Fast 3-launch zero-flush GPU Top-16 + bilinear scorer (1 GPU sync total, ~0.25 ms!).
        if self.top_k == 16 && vocab > 0 && vocab <= 262_144 {
            let (si, ri) = (to_i32(slots)?, to_i32(self.rank)?);
            let anchor_i32 = i32::try_from(anchor.0)
                .map_err(|_| ModelError::InvalidShape("anchor token id overflows i32".into()))?;
            let h_proj =
                backend.reshape(&self.hidden_projection.forward(backend, hs)?, &[si, ri])?;
            let (ids_t, unary_t, pair_t) = backend.dflash_select_gpu(
                logits,
                &h_proj,
                &self.predecessor_codebook,
                &self.successor_codebook,
                anchor_i32,
                self.output_multiplier,
                self.softcap.unwrap_or(0.0),
                vocab_prefix,
                vocab_tail_start,
            )?;
            let mut ev = backend.eval_batch();
            ev.push(&ids_t);
            ev.push(&unary_t);
            ev.push(&pair_t);
            ev.eval()?;
            let flat_ids = ids_t.to_vec_i64()?;
            let flat_unary = unary_t.to_vec_f32()?;
            let pair_scores = pair_t.to_vec_f32()?;

            let mut cand_ids = Vec::with_capacity(slots);
            let mut unary_logits = Vec::with_capacity(slots);
            for s in 0..slots {
                let mut row_ids = Vec::with_capacity(16);
                let mut row_u = Vec::with_capacity(16);
                for c in 0..16 {
                    let idx = s * 16 + c;
                    let id = u32::try_from(flat_ids[idx]).map_err(|_| {
                        ModelError::InvalidShape("negative candidate token id".into())
                    })?;
                    row_ids.push(id);
                    row_u.push(flat_unary[idx]);
                }
                cand_ids.push(row_ids);
                unary_logits.push(row_u);
            }
            return Ok(walk_lattice(
                anchor,
                &cand_ids,
                &unary_logits,
                &pair_scores,
                temperature,
                uniforms,
            ));
        }

        // Generic fallback for non-16 top_k or vocab > 262,144.
        let ki = to_i32(self.top_k)?;
        let raw_idx = backend.topk_indices(logits, ki)?;
        let raw_vals = backend.take_along_axis(logits, &raw_idx, -1)?;
        let mut ev = backend.eval_batch();
        ev.push(&raw_idx);
        ev.push(&raw_vals);
        ev.eval()?;
        let flat_ids = raw_idx.to_vec_i64()?;
        let flat_vals = raw_vals.to_vec_f32()?;
        let (cand_ids, unary_logits) =
            self.sort_unary_topk(slots, &flat_ids, &flat_vals, vocab_prefix, vocab_tail_start)?;
        let pair_scores = self.compute_pair_scores_fallback(backend, hs, anchor, &cand_ids)?;
        Ok(walk_lattice(
            anchor,
            &cand_ids,
            &unary_logits,
            &pair_scores,
            temperature,
            uniforms,
        ))
    }

    #[allow(clippy::type_complexity)]
    fn sort_unary_topk(
        &self,
        slots: usize,
        flat_ids: &[i64],
        flat_vals: &[f32],
        vocab_prefix: i32,
        vocab_tail_start: i32,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<f32>>), ModelError> {
        let k = self.top_k;
        let pre_u32 = u32::try_from(vocab_prefix.max(0)).unwrap_or(0);
        let tail_u32 = u32::try_from(vocab_tail_start.max(0)).unwrap_or(0);
        let mut cand_ids = Vec::with_capacity(slots);
        let mut unary_logits = Vec::with_capacity(slots);
        for s in 0..slots {
            let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(k);
            for c in 0..k {
                let idx = s * k + c;
                let raw_id = u32::try_from(flat_ids[idx])
                    .map_err(|_| ModelError::InvalidShape("negative candidate token id".into()))?;
                let id = if pre_u32 > 0 && raw_id >= pre_u32 {
                    tail_u32.saturating_add(raw_id - pre_u32)
                } else {
                    raw_id
                };
                let mut v = flat_vals[idx] * self.output_multiplier;
                if let Some(cap) = self.softcap {
                    v = (v / cap).tanh() * cap;
                }
                pairs.push((id, v));
            }
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cand_ids.push(pairs.iter().map(|&(id, _)| id).collect());
            unary_logits.push(pairs.iter().map(|&(_, v)| v).collect());
        }
        Ok((cand_ids, unary_logits))
    }

    fn compute_pair_scores_fallback(
        &self,
        backend: &MlxBackend,
        hs: &Tensor,
        anchor: TokenId,
        cand_ids: &[Vec<u32>],
    ) -> Result<Vec<f32>, ModelError> {
        let slots = cand_ids.len();
        let k = self.top_k;
        let (si, ri) = (to_i32(slots)?, to_i32(self.rank)?);
        let anchor_i32 = i32::try_from(anchor.0)
            .map_err(|_| ModelError::InvalidShape("anchor token id overflows i32".into()))?;
        let mut pred_flat = Vec::with_capacity(slots * k);
        let mut succ_flat = Vec::with_capacity(slots * k);
        for (s, row) in cand_ids.iter().enumerate() {
            if s == 0 {
                pred_flat.extend(std::iter::repeat_n(anchor_i32, k));
            } else {
                for &id in &cand_ids[s - 1] {
                    pred_flat.push(i32::try_from(id).map_err(|_| {
                        ModelError::InvalidShape("pred token id overflows i32".into())
                    })?);
                }
            }
            for &id in row {
                succ_flat.push(
                    i32::try_from(id).map_err(|_| {
                        ModelError::InvalidShape("succ token id overflows i32".into())
                    })?,
                );
            }
        }
        let shape_sk = TensorShape::new(vec![slots, k]);
        let pred_t = backend.tensor_from_i32(&pred_flat, &shape_sk)?;
        let succ_t = backend.tensor_from_i32(&succ_flat, &shape_sk)?;
        let preds = backend.take_axis(&self.predecessor_codebook, &pred_t, 0)?;
        let keys = backend.take_axis(&self.successor_codebook, &succ_t, 0)?;
        let h_proj =
            backend.reshape(&self.hidden_projection.forward(backend, hs)?, &[si, 1, ri])?;
        let scaled = backend.mul(&preds, &h_proj)?;
        let keys_t = backend.transpose(&keys, &[0, 2, 1])?;
        Ok(backend.matmul(&scaled, &keys_t)?.to_vec_f32()?)
    }
}

pub(super) fn walk_lattice(
    anchor: TokenId,
    cand_ids: &[Vec<u32>],
    unary_logits: &[Vec<f32>],
    pair_scores: &[f32],
    temperature: f32,
    uniforms: &[f32],
) -> SelectedDraftPath {
    let slots = cand_ids.len();
    let k = cand_ids.first().map_or(0, Vec::len);
    let greedy = temperature <= 0.0;
    let inv_t = if greedy {
        1.0
    } else {
        1.0 / temperature.max(1e-5)
    };

    let mut tokens = Vec::with_capacity(slots);
    let mut q_rows = Vec::with_capacity(slots);
    let mut trunk_cum = Vec::with_capacity(slots);
    let mut cum = 1.0_f32;
    let mut prev_idx = 0usize;

    for s in 0..slots {
        let row_base = (s * k + prev_idx) * k;
        let mut row_scores = vec![0.0_f32; k];
        for c in 0..k {
            row_scores[c] = unary_logits[s][c] + pair_scores[row_base + c];
        }
        let max_v = row_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0_f32; k];
        let mut sum = 0.0_f32;
        for c in 0..k {
            let p = ((row_scores[c] - max_v) * inv_t).exp();
            probs[c] = p;
            sum += p;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 1.0 };
        for p in &mut probs {
            *p *= inv_sum;
        }
        let (chosen, q_row, chosen_prob) = if greedy {
            let mut best = 0usize;
            for c in 1..k {
                if row_scores[c] > row_scores[best] {
                    best = c;
                }
            }
            let mut one_hot = vec![0.0_f32; k];
            one_hot[best] = 1.0;
            (best, one_hot, probs[best])
        } else {
            let u = uniforms
                .get(s)
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 0.999_999);
            let mut cdf = 0.0_f32;
            let mut chosen = k.saturating_sub(1);
            for (c, &p) in probs.iter().enumerate() {
                cdf += p;
                if u < cdf {
                    chosen = c;
                    break;
                }
            }
            let cp = probs[chosen];
            (chosen, probs, cp)
        };
        cum *= DEPTH_DISCOUNT * chosen_prob;
        trunk_cum.push(cum);
        tokens.push(TokenId(cand_ids[s][chosen]));
        q_rows.push(q_row);
        prev_idx = chosen;
    }

    let greedy_tree =
        greedy.then(|| build_best_greedy_tree(anchor, cand_ids, unary_logits, pair_scores, slots));
    let additive_tree = if greedy && additive_spec_tree_enabled() {
        build_additive_greedy_tree(anchor, cand_ids, unary_logits, pair_scores, slots, 4)
    } else {
        None
    };
    // At `temperature > 0.0`, `probs[chosen]` is a single sampled token's probability under a
    // flat distribution (e.g. 0.05..0.20 even when `p(x) == q(x)` and Leviathan acceptance is 100%).
    // Never pass sampled probabilities into `choose_dynamic_k`, or high-temp decode throttles to k=2!
    let dynamic_k = if greedy {
        choose_dynamic_k(&trunk_cum, slots)
    } else {
        slots
    };

    SelectedDraftPath {
        tokens,
        candidate_ids: cand_ids.to_vec(),
        q_rows,
        greedy_tree,
        additive_tree,
        dynamic_k,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_lattice_prefers_high_transition_pair_over_raw_unary_top1() {
        let cand_ids = vec![vec![10, 20], vec![30, 40]];
        let unary = vec![vec![5.0, 4.0], vec![5.0, 4.5]];
        let pair = vec![0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0];
        let path = walk_lattice(TokenId(1), &cand_ids, &unary, &pair, 0.0, &[]);
        assert_eq!(path.tokens, vec![TokenId(20), TokenId(40)]);
        assert_eq!(path.q_rows, vec![vec![0.0, 1.0], vec![0.0, 1.0]]);
    }

    #[test]
    fn walk_lattice_stochastic_temp1_never_throttles_dynamic_k() {
        let k = 16;
        let slots = 7;
        #[allow(clippy::cast_possible_truncation)]
        let cand_ids: Vec<Vec<u32>> = (0..slots)
            .map(|s| (0..k).map(|c| (s * k + c + 10) as u32).collect())
            .collect();
        // Flat temp=1.0 logits -> every sampled token has p ≈ 1/16 = 0.0625.
        let unary = vec![vec![0.0_f32; k]; slots];
        let pair = vec![0.0_f32; slots * k * k];
        let uniforms = vec![0.5_f32; slots];
        let path = walk_lattice(TokenId(1), &cand_ids, &unary, &pair, 1.0, &uniforms);
        assert_eq!(path.dynamic_k, slots);
        assert!(path.greedy_tree.is_none());
    }
}
