//! Incremental active-head GDN affine transition accumulator and optional recording profiler.

use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, QuantizedInt8, Tensor, filter_active_heads};
use oxil_kv::GdnLayerTransition;

use crate::ModelError;
use crate::qwen4::hypic_probe::{
    GDN_PROBE_LAYERS, PendingGdnCapture, build_affine_bf16, prune_heads,
};

/// Optional env-gated (`OXIL_PROFILE_RECORD=1`) phase profiler for cold chunk recording.
#[derive(Default)]
pub(super) struct RecordProfiler {
    pub(super) enabled: bool,
    pub(super) fwd_cap_ms: f64,
    pub(super) qsa_comp_ms: f64,
    pub(super) mtp_ms: f64,
    pub(super) dflash_ms: f64,
    pub(super) gdn_init_ms: f64,
    pub(super) gdn_step_ms: f64,
    pub(super) qsa_concat_ms: f64,
    pub(super) gdn_finish_ms: f64,
    pub(super) ssd_persist_ms: f64,
    pub(super) clear_ms: f64,
    pub(super) gdn_delta_calls: usize,
    pub(super) gdn_active_heads_sum: usize,
    pub(super) sub_steps: usize,
}

impl RecordProfiler {
    pub(super) fn from_env() -> Self {
        let enabled = std::env::var("OXIL_PROFILE_RECORD")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub(super) fn tick(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    pub(super) fn add(slot: &mut f64, t0: Option<Instant>) {
        if let Some(s) = t0 {
            *slot += s.elapsed().as_secs_f64() * 1_000.0;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn dump(&self, total_tokens: usize) {
        if !self.enabled {
            return;
        }
        let sum = (self.fwd_cap_ms
            + self.qsa_comp_ms
            + self.mtp_ms
            + self.dflash_ms
            + self.gdn_init_ms
            + self.gdn_step_ms
            + self.qsa_concat_ms
            + self.gdn_finish_ms
            + self.ssd_persist_ms
            + self.clear_ms)
            .max(1e-6);
        let mean_h = if self.gdn_delta_calls > 0 {
            self.gdn_active_heads_sum as f64 / self.gdn_delta_calls as f64
        } else {
            0.0
        };
        let p = |v: f64| 100.0 * v / sum;
        eprintln!(
            "[OXIL_PROFILE_RECORD] tok={total_tokens} sub={} total={sum:.1}ms ({:.1} tok/s)\n  \
             fwd_cap={:.1}ms ({:.1}%) | qsa_comp={:.1}ms ({:.1}%) | mtp={:.1}ms ({:.1}%) | dflash={:.1}ms ({:.1}%)\n  \
             gdn_init={:.1}ms ({:.1}%) | gdn_step={:.1}ms ({:.1}%) | qsa_concat={:.1}ms ({:.1}%) | gdn_finish={:.1}ms ({:.1}%)\n  \
             ssd={:.1}ms ({:.1}%) | clear={:.1}ms ({:.1}%) | gdn_delta_calls={} mean_active_heads={mean_h:.2}/32",
            self.sub_steps,
            total_tokens as f64 / (sum / 1_000.0),
            self.fwd_cap_ms,
            p(self.fwd_cap_ms),
            self.qsa_comp_ms,
            p(self.qsa_comp_ms),
            self.mtp_ms,
            p(self.mtp_ms),
            self.dflash_ms,
            p(self.dflash_ms),
            self.gdn_init_ms,
            p(self.gdn_init_ms),
            self.gdn_step_ms,
            p(self.gdn_step_ms),
            self.qsa_concat_ms,
            p(self.qsa_concat_ms),
            self.gdn_finish_ms,
            p(self.gdn_finish_ms),
            self.ssd_persist_ms,
            p(self.ssd_persist_ms),
            self.clear_ms,
            p(self.clear_ms),
            self.gdn_delta_calls,
        );
    }
}

/// Per-GDN-layer incremental affine accumulator across sub-steps of one semantic chunk.
pub(super) struct StreamGdnLayerAcc {
    s_start: Tensor,
    s_seam: Option<Tensor>,
    seam_tokens: usize,
    s_seam_ref: Option<QuantizedInt8>,
    gamma_full: Vec<f32>,
    gamma_body: Option<Vec<f32>>,
    active_full: Vec<i32>,
    active_body: Option<Vec<i32>>,
    m_seam: Option<Tensor>,
    m_seam_heads: Vec<i32>,
    m_acc: Option<Tensor>,
    s_end: Tensor,
    conv_state_end: Tensor,
}

#[allow(clippy::too_many_lines)]
pub(super) fn init_stream_gdn(
    backend: &MlxBackend,
    pending: Vec<PendingGdnCapture>,
    decay_threshold: f32,
    prof: &mut RecordProfiler,
) -> Result<Vec<StreamGdnLayerAcc>, ModelError> {
    let mut out = Vec::with_capacity(pending.len());
    let mut batch = backend.eval_batch();
    for (g_idx, p) in pending.into_iter().enumerate() {
        let gamma_full = p.gamma_full.to_vec_f32()?;
        let keep_ref = GDN_PROBE_LAYERS.contains(&g_idx);
        if let Some(seam) = p.seam {
            let gamma_body = seam.gamma_body.to_vec_f32()?;
            let active_body = filter_active_heads(&gamma_body, decay_threshold);
            let active_full: Vec<i32> = filter_active_heads(&gamma_full, decay_threshold)
                .into_iter()
                .filter(|h| active_body.contains(h))
                .collect();
            let m_acc = run_init_transition(
                backend,
                (&seam.k_body, &seam.g_body, &seam.beta_body),
                &active_body,
                &mut batch,
                prof,
            )?;
            let m_seam = run_init_transition(
                backend,
                (&seam.k_seam, &seam.g_seam, &seam.beta_seam),
                &active_full,
                &mut batch,
                prof,
            )?;
            let s_seam_ref = if keep_ref {
                let q = backend.quantize_per_row_int8(&seam.s_seam)?;
                batch.push(&q.data);
                batch.push(&q.scales);
                Some(q)
            } else {
                None
            };
            out.push(StreamGdnLayerAcc {
                s_start: p.s_start,
                s_seam: Some(seam.s_seam),
                seam_tokens: seam.seam_tokens,
                s_seam_ref,
                gamma_full,
                gamma_body: Some(gamma_body),
                m_seam_heads: active_full.clone(),
                active_full,
                active_body: Some(active_body),
                m_seam,
                m_acc,
                s_end: p.s_end,
                conv_state_end: p.conv_state_end,
            });
        } else {
            let active_full = filter_active_heads(&gamma_full, decay_threshold);
            let m_acc = run_init_transition(
                backend,
                (&p.k_full, &p.g_full, &p.beta_full),
                &active_full,
                &mut batch,
                prof,
            )?;
            out.push(StreamGdnLayerAcc {
                s_start: p.s_start,
                s_seam: None,
                seam_tokens: 0,
                s_seam_ref: None,
                gamma_full,
                gamma_body: None,
                active_full,
                active_body: None,
                m_seam: None,
                m_seam_heads: Vec::new(),
                m_acc,
                s_end: p.s_end,
                conv_state_end: p.conv_state_end,
            });
        }
    }
    batch.eval()?;
    Ok(out)
}

fn run_init_transition(
    backend: &MlxBackend,
    (k, g, beta): (&Tensor, &Tensor, &Tensor),
    heads: &[i32],
    batch: &mut oxil_backend::EvalBatch,
    prof: &mut RecordProfiler,
) -> Result<Option<Tensor>, ModelError> {
    if heads.is_empty() {
        return Ok(None);
    }
    prof.gdn_delta_calls += 1;
    prof.gdn_active_heads_sum += heads.len();
    let m = backend.gdn_zero_v_transition(k, g, beta, heads, None, &[])?;
    batch.push(&m);
    Ok(Some(m))
}

pub(super) fn step_stream_gdn(
    backend: &MlxBackend,
    acc_layers: &mut [StreamGdnLayerAcc],
    pending: Vec<PendingGdnCapture>,
    decay_threshold: f32,
    prof: &mut RecordProfiler,
) -> Result<(), ModelError> {
    let mut batch = backend.eval_batch();
    for (acc, p) in acc_layers.iter_mut().zip(pending) {
        let g_sub = p.gamma_full.to_vec_f32()?;
        for (dst, &s) in acc.gamma_full.iter_mut().zip(g_sub.iter()) {
            *dst *= s;
        }
        acc.s_end = p.s_end;
        acc.conv_state_end = p.conv_state_end;
        let (old_heads, new_heads) = if let (Some(g_body), Some(prev_body)) =
            (acc.gamma_body.as_mut(), acc.active_body.as_mut())
        {
            for (dst, &s) in g_body.iter_mut().zip(g_sub.iter()) {
                *dst *= s;
            }
            let nb = keep_above(prev_body, g_body, decay_threshold);
            let nf: Vec<i32> = keep_above(&acc.active_full, &acc.gamma_full, decay_threshold)
                .into_iter()
                .filter(|h| nb.contains(h))
                .collect();
            acc.active_full = nf;
            let old = std::mem::replace(prev_body, nb.clone());
            (old, nb)
        } else {
            let nf = keep_above(&acc.active_full, &acc.gamma_full, decay_threshold);
            let old = std::mem::replace(&mut acc.active_full, nf.clone());
            (old, nf)
        };
        if let Some(m_prev) = acc.m_acc.take()
            && !new_heads.is_empty()
        {
            let prev_pos = map_head_positions(&old_heads, &new_heads)?;
            prof.gdn_delta_calls += 1;
            prof.gdn_active_heads_sum += new_heads.len();
            let composed = backend.gdn_zero_v_transition(
                &p.k_full,
                &p.g_full,
                &p.beta_full,
                &new_heads,
                Some(&m_prev),
                &prev_pos,
            )?;
            batch.push(&composed);
            acc.m_acc = Some(composed);
        }
    }
    batch.eval()?;
    Ok(())
}

pub(super) fn finish_stream_gdn(
    backend: &MlxBackend,
    acc_layers: Vec<StreamGdnLayerAcc>,
) -> Result<Vec<GdnLayerTransition>, ModelError> {
    let mut transitions = Vec::with_capacity(acc_layers.len());
    let mut batch = backend.eval_batch();
    for acc in acc_layers {
        let s_end_bf16 = backend.cast_bf16(&acc.s_end)?;
        batch.push(&s_end_bf16);
        let dk = i32::try_from(acc.s_end.shape().get(3).copied().unwrap_or(128)).unwrap_or(128);
        let dv = i32::try_from(acc.s_end.shape().get(2).copied().unwrap_or(128)).unwrap_or(128);

        let (full, body) = if let (Some(s_seam), Some(active_body)) = (acc.s_seam, acc.active_body)
        {
            let body_aff = build_affine_bf16(
                backend,
                &s_seam,
                &acc.s_end,
                acc.m_acc.as_ref(),
                &active_body,
                dv,
                dk,
                &mut batch,
            )?;
            let m_full = match (acc.m_seam.as_ref(), acc.m_acc.as_ref()) {
                (Some(ms), Some(mb)) if !acc.active_full.is_empty() => {
                    let seam_sub = prune_heads(backend, ms, &acc.m_seam_heads, &acc.active_full)?;
                    let body_sub = prune_heads(backend, mb, &active_body, &acc.active_full)?;
                    match (seam_sub, body_sub) {
                        (Some(s_mat), Some(b_mat)) => Some(backend.matmul(&s_mat, &b_mat)?),
                        _ => None,
                    }
                }
                _ => None,
            };
            let full_aff = build_affine_bf16(
                backend,
                &acc.s_start,
                &acc.s_end,
                m_full.as_ref(),
                &acc.active_full,
                dv,
                dk,
                &mut batch,
            )?;
            (full_aff, Some(body_aff))
        } else {
            let full_aff = build_affine_bf16(
                backend,
                &acc.s_start,
                &acc.s_end,
                acc.m_acc.as_ref(),
                &acc.active_full,
                dv,
                dk,
                &mut batch,
            )?;
            (full_aff, None)
        };

        transitions.push(GdnLayerTransition {
            s_end: s_end_bf16,
            full: Some(full),
            body,
            seam_tokens: acc.seam_tokens,
            conv_state_end: acc.conv_state_end,
            s_seam_reference: acc.s_seam_ref,
        });
    }
    batch.eval()?;
    Ok(transitions)
}

fn map_head_positions(old_heads: &[i32], new_heads: &[i32]) -> Result<Vec<i32>, ModelError> {
    let mut pos = Vec::with_capacity(new_heads.len());
    for &h in new_heads {
        let idx = old_heads.iter().position(|&oh| oh == h).ok_or_else(|| {
            ModelError::InvalidShape("active head missing from parent set".into())
        })?;
        pos.push(i32::try_from(idx).unwrap_or(0));
    }
    Ok(pos)
}

fn keep_above(heads: &[i32], gammas: &[f32], threshold: f32) -> Vec<i32> {
    heads
        .iter()
        .copied()
        .filter(|&h| {
            gammas
                .get(usize::try_from(h).unwrap_or(0))
                .copied()
                .unwrap_or(0.0)
                >= threshold
        })
        .collect()
}
