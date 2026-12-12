//! `HYPIC-Qwen4` deduplicated hybrid BF16/INT8 affine extraction, seam drift probing, and snapshots.

use oxil_backend::{ComputeBackend, EvalBatch, GdnAffineInt8, MlxBackend, Tensor, TensorShape};
use oxil_kv::{
    CachedChunkEntry, DriftObservation, GdnLayerTransition, QsaCompressed, QsaLayerChunk,
};

use crate::ModelError;
use crate::qwen4::attention::QsaStepCapture;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::KvQuantMode;

/// Optional seam/body slices captured when a chunk is longer than `seam_tokens`.
pub(crate) struct PendingGdnSeam {
    pub(crate) k_seam: Tensor,
    pub(crate) g_seam: Tensor,
    pub(crate) beta_seam: Tensor,
    pub(crate) k_body: Tensor,
    pub(crate) g_body: Tensor,
    pub(crate) beta_body: Tensor,
    pub(crate) s_seam: Tensor,
    pub(crate) gamma_body: Tensor,
    pub(crate) seam_tokens: usize,
}

/// Deferred per-layer GDN tensors captured during a chunk forward pass with zero GPU syncs.
pub(crate) struct PendingGdnCapture {
    pub(crate) seam: Option<PendingGdnSeam>,
    pub(crate) k_full: Tensor,
    pub(crate) g_full: Tensor,
    pub(crate) beta_full: Tensor,
    pub(crate) s_start: Tensor,
    pub(crate) s_end: Tensor,
    pub(crate) conv_state_end: Tensor,
    pub(crate) gamma_full: Tensor,
}

/// Six evenly spaced GDN layer indices (out of 30) sampled for `DeltaS` seam drift probing.
pub(super) const GDN_PROBE_LAYERS: [usize; 6] = [0, 5, 10, 15, 20, 29];

/// Captures prefix-only per-row INT8 `s_end` + `conv_state_end` directly from `cache`
/// (skips expensive affine `M/U` extraction on Chunk 0 and ephemeral short query chunks).
pub(super) fn finalize_prefix_only_gdn(
    backend: &MlxBackend,
    hidden: &Tensor,
    qsa_layers: &[QsaLayerChunk],
    cache: &Qwen4Cache,
) -> Result<Vec<GdnLayerTransition>, ModelError> {
    let mut batch = backend.eval_batch();
    batch.push(hidden);
    for q in qsa_layers {
        batch.push(&q.pre_rope_k);
        batch.push(&q.values);
        batch.push(&q.raw_index_keys);
    }
    let mut transitions = Vec::new();
    for slot in &cache.layers {
        if let LayerCache::Gdn(gdn) = slot {
            let st = gdn
                .recurrent_state
                .as_ref()
                .ok_or_else(|| ModelError::InvalidShape("missing GDN state".into()))?;
            let conv = gdn
                .conv_state
                .as_ref()
                .ok_or_else(|| ModelError::InvalidShape("missing GDN conv state".into()))?;
            let s_end = backend.cast_bf16(st)?;
            batch.push(&s_end);
            batch.push(conv);
            transitions.push(GdnLayerTransition {
                s_end,
                full: None,
                body: None,
                seam_tokens: 0,
                conv_state_end: conv.clone(),
                s_seam_reference: None,
            });
        }
    }
    batch.eval()?;
    Ok(transitions)
}

/// Measures live seam KV L2 drift (early/mid/deep QSA layers) and `DeltaS` GDN state shift
/// (6 probe layers) in ONE single batched GPU evaluation (`~2 ms`).
#[allow(clippy::cast_precision_loss)]
pub(super) fn probe_seam_drift(
    backend: &MlxBackend,
    live_qsa: &[QsaStepCapture],
    live_len: usize,
    seam_tokens: usize,
    cached_next: &CachedChunkEntry,
    cache: &Qwen4Cache,
) -> Result<DriftObservation, ModelError> {
    let half = seam_tokens / 2;
    let live_start = live_len.saturating_sub(seam_tokens) + half;
    let n_qsa = live_qsa.len();
    let qsa_indices: Vec<usize> = if n_qsa >= 3 {
        vec![0, n_qsa / 2, n_qsa - 1]
    } else {
        (0..n_qsa).collect()
    };

    let mut batch = backend.eval_batch();
    let mut qsa_scalars = Vec::with_capacity(qsa_indices.len());
    for q_idx in qsa_indices {
        let live_s = raw_qsa_chunk(&live_qsa[q_idx]).slice_tokens(backend, live_start, live_len)?;
        let ref_s = cached_next.qsa.layers[q_idx].slice_tokens(backend, half, seam_tokens)?;
        let (ref_k, ref_v, _) = ref_s.materialize_bf16(backend)?;
        let dk = backend.rel_l2_diff_tensor(&live_s.pre_rope_k, &ref_k)?;
        let dv = backend.rel_l2_diff_tensor(&live_s.values, &ref_v)?;
        batch.push(&dk);
        batch.push(&dv);
        qsa_scalars.push((q_idx, dk, dv));
    }

    let mut gdn_scalars = Vec::with_capacity(GDN_PROBE_LAYERS.len());
    let mut g_idx = 0usize;
    for slot in &cache.layers {
        if let LayerCache::Gdn(gdn) = slot {
            if let (Some(live_st), Some(ref_q)) = (
                gdn.recurrent_state.as_ref(),
                cached_next.gdn.layers[g_idx].s_seam_reference.as_ref(),
            ) {
                let ref_st = backend.dequantize_per_row_int8(ref_q)?;
                let d = backend.rel_l2_diff_tensor(live_st, &ref_st)?;
                batch.push(&d);
                gdn_scalars.push(d);
            }
            g_idx += 1;
        }
    }
    batch.eval()?;

    let mut early = 0.0_f32;
    let mut deep = 0.0_f32;
    let mut max_kv = 0.0_f32;
    for (q_idx, dk_t, dv_t) in qsa_scalars {
        let dk = dk_t.to_vec_f32()?.first().copied().unwrap_or(0.0);
        let dv = dv_t.to_vec_f32()?.first().copied().unwrap_or(0.0);
        let drift = f32::midpoint(dk, dv);
        if q_idx == 0 {
            early = drift;
        }
        if q_idx + 1 == n_qsa {
            deep = drift;
        }
        max_kv = max_kv.max(drift);
    }

    let mut gdn_sum = 0.0_f32;
    let mut gdn_max = 0.0_f32;
    for d_t in &gdn_scalars {
        let d = d_t.to_vec_f32()?.first().copied().unwrap_or(0.0);
        gdn_sum += d;
        gdn_max = gdn_max.max(d);
    }
    let gdn_mean = if gdn_scalars.is_empty() {
        0.0
    } else {
        gdn_sum / (gdn_scalars.len() as f32)
    };
    Ok(DriftObservation {
        seam_kv_drift_early: early,
        seam_kv_drift_deep: deep,
        seam_kv_drift_max: max_kv,
        gdn_state_drift_mean: gdn_mean,
        gdn_state_drift_max: gdn_max,
    })
}

fn raw_qsa_chunk(cap: &QsaStepCapture) -> QsaLayerChunk {
    QsaLayerChunk {
        pre_rope_k: cap.pre_rope_k.clone(),
        values: cap.values.clone(),
        raw_index_keys: cap.raw_index_keys.clone(),
        compressed: None,
    }
}

/// Compresses captured QSA layers into `RoPE-split TQ4` (`tq4` mode) or `K8V8` INT8 (`bf16`),
/// reusing live-packed `values_tq4` when available to avoid re-packing `V`.
pub(super) fn compress_qsa_layers(
    backend: &MlxBackend,
    qsa_layers: &[QsaStepCapture],
    rotary_dim: usize,
    kv_mode: KvQuantMode,
) -> Result<Vec<QsaLayerChunk>, ModelError> {
    qsa_layers
        .iter()
        .map(|cap| {
            let raw = raw_qsa_chunk(cap);
            Ok(match kv_mode {
                KvQuantMode::TurboQuant4 => raw.compress_rope_split_tq4_with_v(
                    backend,
                    rotary_dim,
                    cap.values_tq4.as_ref(),
                )?,
                KvQuantMode::Bf16 => raw.compress_int8(backend, rotary_dim)?,
            })
        })
        .collect()
}

/// Pushes all device tensors inside a compressed (or raw) [`QsaLayerChunk`] onto `batch`.
pub(super) fn push_qsa_eval(batch: &mut EvalBatch, layer: &QsaLayerChunk) {
    match layer.compressed.as_ref() {
        Some(QsaCompressed::RopeSplitTq4(r)) => {
            batch.push(&r.k_rope_int8.data);
            batch.push(&r.k_rope_int8.scales);
            batch.push(&r.k_nope_tq4.codes);
            batch.push(&r.k_nope_tq4.scales);
            batch.push(&r.values_tq4.codes);
            batch.push(&r.values_tq4.scales);
            batch.push(&r.raw_index_keys_int8.data);
            batch.push(&r.raw_index_keys_int8.scales);
        }
        Some(QsaCompressed::Int8(c)) => {
            batch.push(&c.pre_rope_k_int8.data);
            batch.push(&c.pre_rope_k_int8.scales);
            batch.push(&c.values_int8.data);
            batch.push(&c.values_int8.scales);
            batch.push(&c.raw_index_keys_int8.data);
            batch.push(&c.raw_index_keys_int8.scales);
        }
        None => {
            batch.push(&layer.pre_rope_k);
            batch.push(&layer.values);
            batch.push(&layer.raw_index_keys);
        }
    }
}

/// Extracts the active PLE layer's dilated convolution state and trailing n-gram token history.
pub(super) fn extract_ple_state(
    cache: &Qwen4Cache,
    ple_layer_idx: Option<usize>,
) -> (Option<Tensor>, Vec<i64>) {
    let Some(idx) = ple_layer_idx else {
        return (None, Vec::new());
    };
    match cache.layers.get(idx) {
        Some(LayerCache::Gdn(gdn)) => (gdn.ple_conv_state.clone(), gdn.ple_token_history.clone()),
        _ => (None, Vec::new()),
    }
}

/// Slices a `[1, H_old, ...]` active-head tensor down to `new_heads` (`None` if empty).
pub(super) fn prune_heads(
    backend: &MlxBackend,
    tensor: &Tensor,
    old_heads: &[i32],
    new_heads: &[i32],
) -> Result<Option<Tensor>, ModelError> {
    if new_heads.is_empty() {
        return Ok(None);
    }
    if old_heads == new_heads {
        return Ok(Some(tensor.clone()));
    }
    let mut pos = Vec::with_capacity(new_heads.len());
    for &h in new_heads {
        let idx = old_heads.iter().position(|&oh| oh == h).ok_or_else(|| {
            ModelError::InvalidShape("active head missing from parent set".into())
        })?;
        pos.push(i32::try_from(idx).unwrap_or(0));
    }
    let idx_t = backend.tensor_from_i32(&pos, &TensorShape::new(vec![pos.len()]))?;
    Ok(Some(backend.take_axis(tensor, &idx_t, 1)?))
}

/// Computes `U[active] = S_end[active] - S_start[active] @ M` and packs `(M, U)` in BF16.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_affine_bf16(
    backend: &MlxBackend,
    s_start: &Tensor,
    s_end: &Tensor,
    m_f32: Option<&Tensor>,
    active_heads: &[i32],
    dv: i32,
    dk: i32,
    batch: &mut EvalBatch,
) -> Result<GdnAffineInt8, ModelError> {
    let Some(m) = m_f32.filter(|_| !active_heads.is_empty()) else {
        let m_empty = backend.cast_bf16(&backend.zeros_f32(&[1, 0, dk, dk])?)?;
        let u_empty = backend.cast_bf16(&backend.zeros_f32(&[1, 0, dv, dk])?)?;
        batch.push(&m_empty);
        batch.push(&u_empty);
        return Ok(GdnAffineInt8 {
            active_v_heads: Vec::new(),
            m_active: m_empty,
            u_active: u_empty,
        });
    };
    let idx_t =
        backend.tensor_from_i32(active_heads, &TensorShape::new(vec![active_heads.len()]))?;
    let s_start_act = backend.take_axis(s_start, &idx_t, 1)?;
    let s_end_act = backend.take_axis(s_end, &idx_t, 1)?;
    let propagated = backend.matmul(&s_start_act, m)?;
    let u_f32 = backend.sub(&s_end_act, &propagated)?;
    let m_bf16 = backend.cast_bf16(m)?;
    let u_bf16 = backend.cast_bf16(&u_f32)?;
    batch.push(&m_bf16);
    batch.push(&u_bf16);
    Ok(GdnAffineInt8 {
        active_v_heads: active_heads.to_vec(),
        m_active: m_bf16,
        u_active: u_bf16,
    })
}

/// Concatenates tensors along `axis` in a single MLX `concatenate` op.
pub(super) fn concat_axis(
    backend: &MlxBackend,
    items: &[Tensor],
    axis: i32,
) -> Result<Tensor, ModelError> {
    if items.is_empty() {
        return Err(ModelError::InvalidShape("empty concat list".into()));
    }
    Ok(backend.concat_many(items, axis)?)
}
