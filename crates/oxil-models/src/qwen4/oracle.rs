//! Numerical oracle helpers for layer-by-layer and logit parity verification against `libmlx`.

use oxil_backend::{MlxBackend, Tensor, TokenId};
use serde::Serialize;

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::hyper_conn::GatedResidual;

/// Per-layer activation error between candidate and reference forward passes.
#[derive(Debug, Clone, Serialize)]
pub struct LayerTrace {
    /// Zero-based decoder layer index (`0..num_hidden_layers`).
    pub layer_idx: usize,
    /// Maximum absolute element-wise difference in FP32.
    pub max_abs_diff: f32,
    /// Relative L2 error `||cand - ref||_2 / (||ref||_2 + 1e-12)` in FP32.
    pub rel_l2: f32,
}

/// Logit-level numerical parity metrics between a candidate tensor and reference tensor.
#[derive(Debug, Clone, Serialize)]
pub struct LogitOracleMetrics {
    /// Forward KL divergence `KL(P_ref || P_cand)` in FP32.
    pub kl_fwd: f64,
    /// Reverse KL divergence `KL(P_cand || P_ref)` in FP32.
    pub kl_rev: f64,
    /// Whether greedy argmax matches exactly.
    pub top1_match: bool,
    /// Number of shared tokens between candidate and reference top-5 sets (`0..=5`).
    pub top5_overlap: usize,
    /// Maximum absolute logit difference in FP32 across the full vocabulary.
    pub max_abs_logit_diff: f32,
    /// Greedy token predicted by the candidate path.
    pub cand_top1: u32,
    /// Greedy token predicted by the reference path.
    pub ref_top1: u32,
}

impl Qwen4MoeModel {
    /// Runs the unfused `libmlx` reference forward path for a single decode token (`B = 1, L = 1`),
    /// optionally capturing post-layer materialized hidden states `[1, 1, hc * H]` for every layer.
    pub fn forward_decode_reference_one(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
        capture_layers: bool,
    ) -> Result<(Tensor, Vec<Tensor>), ModelError> {
        let h = to_i32(self.config.hidden_size)?;
        let hc = to_i32(self.config.hc_count)?;
        let id = i32::try_from(token.0)
            .map_err(|_| ModelError::InvalidShape("token id overflows i32".into()))?;
        let emb_2d = self.embed_tokens.forward_single(backend, id)?;
        let embedded = backend.reshape(&emb_2d, &[1, 1, h])?;
        let mut hidden = backend.tile(&embedded, &[1, 1, hc])?;
        let tok_slice = [token];
        let mut traces = Vec::with_capacity(if capture_layers { self.layers.len() } else { 0 });

        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let (after_attn, pending, _) = layer
                .forward_prefill_step_tapped(backend, &hidden, None, &tok_slice, slot, None)?;
            hidden = match pending {
                Some((branch, inj)) => GatedResidual::inject(backend, &after_attn, &branch, &inj)?,
                None => after_attn,
            };
            if capture_layers {
                traces.push(hidden.clone());
            }
        }

        let mixed = self.hyper_connection_mixer.mix_only(backend, &hidden)?;
        let logits = self.lm_head.forward(backend, &mixed)?;
        Ok((logits, traces))
    }

    /// Runs the fused fast decode path (`B = 1, L = 1`), optionally capturing materialized
    /// post-layer hidden states `[1, 1, hc * H]` for every layer.
    pub fn forward_decode_one_audited(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
        capture_layers: bool,
    ) -> Result<(Tensor, Vec<Tensor>), ModelError> {
        if let Some(direct) =
            self.try_forward_decode_one_direct(backend, token, cache, capture_layers)?
        {
            return Ok(direct);
        }
        if !capture_layers {
            return Ok((self.forward_decode_one(backend, token, cache)?, Vec::new()));
        }
        let h = to_i32(self.config.hidden_size)?;
        let hc = to_i32(self.config.hc_count)?;
        let id = i32::try_from(token.0)
            .map_err(|_| ModelError::InvalidShape("token id overflows i32".into()))?;
        let emb_2d = self.embed_tokens.forward_single(backend, id)?;
        let embedded = backend.reshape(&emb_2d, &[1, 1, h])?;
        let mut hidden = backend.tile(&embedded, &[1, 1, hc])?;
        let mut pending: Option<(Tensor, Tensor)> = None;
        let tok_slice = [token];
        let mut traces = Vec::with_capacity(self.layers.len());

        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let (next_hidden, next_pending) =
                layer.forward_decode_step(backend, &hidden, pending, &tok_slice, slot)?;
            hidden = next_hidden;
            pending = next_pending;
            let materialized = match pending.as_ref() {
                Some((branch, inj)) => GatedResidual::inject(backend, &hidden, branch, inj)?,
                None => hidden.clone(),
            };
            traces.push(materialized);
        }

        let mixed =
            self.hyper_connection_mixer
                .mix_only_decode(backend, &hidden, pending.as_ref())?;
        let logits = self.lm_head.forward(backend, &mixed)?;
        Ok((logits, traces))
    }

    /// Runs batched linear verification (`1 <= tokens.len() <= 8`), commits all `tokens.len()`
    /// positions into `cache`, and returns `[1, L, vocab_size]` logits for oracle comparison.
    pub fn forward_verify_batch_oracle(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
    ) -> Result<Tensor, ModelError> {
        let lin_parents = crate::qwen4::spec_tree::linear_parents(tokens.len());
        if let Some(dir) = self.try_forward_verify_direct(
            backend,
            tokens,
            &lin_parents,
            cache,
            &[],
            DFlashTapMode::LayerOutputMean,
            true,
            false,
        )? {
            let commit_indices: Vec<usize> = (0..tokens.len()).collect();
            let _ =
                self.commit_verify_direct(backend, cache, &dir.state, &commit_indices, 0, false)?;
            return dir.logits.ok_or_else(|| {
                ModelError::InvalidShape("direct verify oracle did not return logits".into())
            });
        }
        let (logits, _, state, _) = self.forward_verify_batch_tapped(
            backend,
            tokens,
            cache,
            &[],
            DFlashTapMode::LayerOutputMean,
        )?;
        self.commit_verify_state(backend, cache, state, tokens.len())?;
        Ok(logits)
    }
}

/// Computes exact FP32 forward/reverse KL, top-1 match, top-5 set overlap, and max-abs logit diff
/// for the last sequence position of `cand_logits` vs `ref_logits` (`[1, L, V]` or `[1, 1, V]`).
pub fn compute_logit_oracle_metrics(
    backend: &MlxBackend,
    cand_logits: &Tensor,
    ref_logits: &Tensor,
) -> Result<LogitOracleMetrics, ModelError> {
    let kl_fwd = backend.kl_divergence_last_token(cand_logits, ref_logits)?;
    let kl_rev = backend.kl_divergence_last_token(ref_logits, cand_logits)?;
    let cand_vec = last_token_row_f32(backend, cand_logits)?;
    let ref_vec = last_token_row_f32(backend, ref_logits)?;
    if cand_vec.len() != ref_vec.len() || cand_vec.is_empty() {
        return Err(ModelError::InvalidShape(format!(
            "oracle logit vocab mismatch: cand={} ref={}",
            cand_vec.len(),
            ref_vec.len()
        )));
    }
    let mut max_abs = 0.0_f32;
    let mut non_finite = false;
    for (&c, &r) in cand_vec.iter().zip(ref_vec.iter()) {
        if !c.is_finite() || !r.is_finite() {
            non_finite = true;
            max_abs = f32::NAN;
        } else if !non_finite {
            let d = (c - r).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    let cand_top5 = top_k_indices(&cand_vec, 5);
    let ref_top5 = top_k_indices(&ref_vec, 5);
    let cand_top1 = cand_top5[0];
    let ref_top1 = ref_top5[0];
    let top5_overlap = if non_finite {
        0
    } else {
        cand_top5.iter().filter(|id| ref_top5.contains(id)).count()
    };

    Ok(LogitOracleMetrics {
        kl_fwd: if non_finite { f64::NAN } else { kl_fwd },
        kl_rev: if non_finite { f64::NAN } else { kl_rev },
        top1_match: !non_finite && cand_top1 == ref_top1,
        top5_overlap,
        max_abs_logit_diff: max_abs,
        cand_top1,
        ref_top1,
    })
}

/// Compares materialized per-layer hidden tensors in FP32 and returns per-layer error metrics.
#[allow(clippy::cast_possible_truncation)]
pub fn compare_layer_traces(
    cand_layers: &[Tensor],
    ref_layers: &[Tensor],
) -> Result<Vec<LayerTrace>, ModelError> {
    if cand_layers.len() != ref_layers.len() {
        return Err(ModelError::InvalidShape(format!(
            "layer trace count mismatch: cand={} ref={}",
            cand_layers.len(),
            ref_layers.len()
        )));
    }
    let mut out = Vec::with_capacity(cand_layers.len());
    for (layer_idx, (c, r)) in cand_layers.iter().zip(ref_layers.iter()).enumerate() {
        let cv = c.to_vec_f32()?;
        let rv = r.to_vec_f32()?;
        if cv.len() != rv.len() {
            return Err(ModelError::InvalidShape(format!(
                "layer {layer_idx} element mismatch: cand={} ref={}",
                cv.len(),
                rv.len()
            )));
        }
        let mut max_abs = 0.0_f32;
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        let mut non_finite = false;
        for (&a, &b) in cv.iter().zip(rv.iter()) {
            if !a.is_finite() || !b.is_finite() {
                non_finite = true;
                max_abs = f32::NAN;
                diff_sq = f64::NAN;
                break;
            }
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            diff_sq += f64::from(a - b) * f64::from(a - b);
            ref_sq += f64::from(b) * f64::from(b);
        }
        let rel_l2 = if non_finite {
            f32::NAN
        } else {
            (diff_sq.sqrt() / (ref_sq.sqrt() + 1e-12)) as f32
        };
        out.push(LayerTrace {
            layer_idx,
            max_abs_diff: max_abs,
            rel_l2,
        });
    }
    Ok(out)
}

fn last_token_row_f32(backend: &MlxBackend, logits: &Tensor) -> Result<Vec<f32>, ModelError> {
    let shape = logits.shape();
    if shape.len() == 3 {
        let seq = to_i32(shape[1])?;
        let vocab = to_i32(shape[2])?;
        let row = if seq > 1 {
            backend.slice(logits, &[0, seq - 1, 0], &[1, seq, vocab])?
        } else {
            logits.clone()
        };
        Ok(row.to_vec_f32()?)
    } else {
        Ok(logits.to_vec_f32()?)
    }
}

#[allow(clippy::cast_possible_truncation)]
fn top_k_indices(vals: &[f32], k: usize) -> Vec<u32> {
    let keep = k.min(vals.len());
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(keep + 1);
    for (idx, &v) in vals.iter().enumerate() {
        if best.len() == keep && v <= best[keep - 1].1 {
            continue;
        }
        let pos = best
            .iter()
            .position(|&(_, bv)| v > bv)
            .unwrap_or(best.len());
        best.insert(pos, (idx as u32, v));
        if best.len() > keep {
            best.pop();
        }
    }
    best.into_iter().map(|(id, _)| id).collect()
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
