//! Load-time quantized weight fusion with per-layer GPU cache draining (64 GB RAM safe).

use oxil_backend::{EvalBatch, FitqSwitchProj, MlxBackend, QuantArgs, Tensor};

use crate::ModelError;
use crate::fitq::weights::{fuse_plain8_run, fuse_trellis_run, fuse_trellis_switch_pair};
use crate::fitq::{TrellisCode, TrellisMixedSwitchLinear, TrellisSwitchLinear, TrellisWarmupSig};
use crate::weights::{EmbeddingWeights, LinearWeights};

/// Stacked `MoE` expert projection supporting both dense (`gather_mm`) and MLX quantized (`gather_qmm`) weights.
pub enum SwitchLinearWeights {
    /// Unquantized stacked expert matrix `[num_experts, out_features, in_features]`.
    Dense(Tensor),
    /// Quantized stacked expert matrix with per-group `scales` and optional affine `biases`.
    Quantized {
        /// Packed quantized weights.
        weight: Tensor,
        /// Per-group scale factors.
        scales: Tensor,
        /// Optional affine zero-point biases.
        biases: Option<Tensor>,
        /// Bit-width per element.
        bits: i32,
        /// Quantization group size.
        group_size: i32,
        /// Quantization mode string.
        mode: String,
    },
    /// Homogeneous FITQ / `oQh` v2 stacked trellis expert matrix (all experts share one code).
    Trellis(Box<TrellisSwitchLinear>),
    /// Heterogeneous FITQ v1.0 stacked trellis expert matrix (per-expert codes, §8.2).
    TrellisMixed(Box<TrellisMixedSwitchLinear>),
}

impl SwitchLinearWeights {
    /// Returns `(weight, scales, biases, bits, group_size)` if affine-quantized with biases.
    #[must_use]
    pub fn as_quantized_affine(&self) -> Option<(&Tensor, &Tensor, &Tensor, i32, i32)> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases: Some(b),
                bits,
                group_size,
                mode,
            } if mode == "affine" => Some((weight, scales, b, *bits, *group_size)),
            _ => None,
        }
    }

    /// Returns `true` if this switch-linear uses FITQ trellis weights (homogeneous or mixed).
    #[must_use]
    pub const fn is_trellis(&self) -> bool {
        matches!(self, Self::Trellis(_) | Self::TrellisMixed(_))
    }

    /// Borrows `(num_experts, FitqSwitchProj)` if this switch-linear uses FITQ trellis weights.
    #[must_use]
    pub fn as_trellis_switch_proj(&self) -> Option<(usize, FitqSwitchProj<'_>)> {
        match self {
            Self::Trellis(t) => Some((t.num_experts, t.as_switch_proj())),
            Self::TrellisMixed(tm) => Some((tm.num_experts, tm.as_switch_proj())),
            Self::Dense(_) | Self::Quantized { .. } => None,
        }
    }

    /// Registers stacked expert weight buffers into OXIL's detached `MTLResidencySet` heartbeat.
    pub(crate) fn register_resident(&self, backend: &MlxBackend) {
        match self {
            Self::Dense(w) => backend.register_resident_weight(w),
            Self::Quantized {
                weight,
                scales,
                biases,
                ..
            } => {
                backend.register_resident_weight(weight);
                backend.register_resident_weight(scales);
                if let Some(b) = biases.as_ref() {
                    backend.register_resident_weight(b);
                }
            }
            Self::Trellis(t) => {
                backend.register_resident_weight(&t.words);
                backend.register_resident_weight(&t.rscale);
            }
            Self::TrellisMixed(tm) => {
                backend.register_resident_weight(&tm.words);
                backend.register_resident_weight(&tm.rscale);
            }
        }
    }

    /// Collects distinct stacked `Switch` trellis signatures for boot shader warmup.
    pub(crate) fn collect_trellis_signatures(&self, out: &mut Vec<TrellisWarmupSig>) {
        match self {
            Self::Trellis(t) => out.push(TrellisWarmupSig::Switch {
                code: t.code,
                rot_in: t.rot_in,
                rot_out: t.rot_out,
                shared_isign: t.shared_isign,
                is_mixed: false,
            }),
            Self::TrellisMixed(tm) => {
                for &code in &tm.expert_codes {
                    out.push(TrellisWarmupSig::Switch {
                        code,
                        rot_in: tm.rot_in,
                        rot_out: tm.rot_out,
                        shared_isign: tm.shared_isign,
                        is_mixed: true,
                    });
                }
            }
            Self::Dense(_) | Self::Quantized { .. } => {}
        }
    }

    /// Applies selected expert projections to `x` using `rhs_indices`.
    pub fn forward(
        &self,
        backend: &MlxBackend,
        x: &Tensor,
        rhs_indices: &Tensor,
        sorted_indices: bool,
    ) -> Result<Tensor, ModelError> {
        match self {
            Self::Dense(w) => Ok(backend.gather_mm(x, w, rhs_indices, sorted_indices)?),
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => Ok(backend.gather_qmm(
                x,
                weight,
                scales,
                biases.as_ref(),
                rhs_indices,
                QuantArgs {
                    group_size: *group_size,
                    bits: *bits,
                    mode,
                },
                sorted_indices,
            )?),
            Self::Trellis(_) | Self::TrellisMixed(_) => {
                self.forward_trellis(backend, x, rhs_indices, sorted_indices)
            }
        }
    }

    fn forward_trellis(
        &self,
        backend: &MlxBackend,
        x: &Tensor,
        rhs_indices: &Tensor,
        sorted_indices: bool,
    ) -> Result<Tensor, ModelError> {
        let Some((num_experts, proj)) = self.as_trellis_switch_proj() else {
            return Err(ModelError::InvalidShape(
                "expected trellis switch linear".into(),
            ));
        };
        if !sorted_indices {
            return Err(ModelError::UnsupportedFormat(
                "FITQ trellis SwitchLinear requires sorted_indices = true (use moe_sort_tokens_with_inv or fused decode)".into(),
            ));
        }
        let x_shape = x.shape();
        let (m_tot, k_in) = match x_shape.as_slice() {
            [m, 1, k] | [m, k] => (*m, *k),
            _ => {
                return Err(ModelError::InvalidShape(format!(
                    "trellis SwitchLinear sorted forward expects [M, 1, K] or [M, K], got {x_shape:?}"
                )));
            }
        };
        let m_i32 = i32::try_from(m_tot)
            .map_err(|_| ModelError::InvalidShape("M_tot overflows i32".into()))?;
        let k_i32 =
            i32::try_from(k_in).map_err(|_| ModelError::InvalidShape("K overflows i32".into()))?;
        let n_i32 = i32::try_from(proj.out_features)
            .map_err(|_| ModelError::InvalidShape("out_features overflows i32".into()))?;
        let x_2d = if x_shape.len() == 2 {
            x.clone()
        } else {
            backend.reshape(x, &[m_i32, k_i32])?
        };
        let y_2d = backend.fitq_trellis_moe_prefill(&x_2d, rhs_indices, num_experts, &proj)?;
        if x_shape.len() == 3 {
            Ok(backend.reshape(&y_2d, &[m_i32, 1, n_i32])?)
        } else {
            Ok(y_2d)
        }
    }
}

#[derive(PartialEq, Eq)]
enum FusionKey {
    Dense,
    Quantized {
        bits: i32,
        group_size: i32,
        mode: String,
        has_bias: bool,
    },
    Trellis {
        code: TrellisCode,
        in_features: usize,
        rot_in: u16,
        rot_out: u16,
        has_isign: bool,
        has_osign: bool,
        osign_ndim: Option<usize>,
        isign_digest: [u8; 32],
    },
    Plain8 {
        in_features: usize,
        rot_in: u16,
        rot_out: u16,
        has_isign: bool,
        has_osign: bool,
        osign_ndim: Option<usize>,
        isign_digest: [u8; 32],
    },
}

fn linear_fusion_key(item: &LinearWeights) -> Option<FusionKey> {
    match item {
        LinearWeights::Dense(_) => Some(FusionKey::Dense),
        LinearWeights::Quantized {
            biases,
            bits,
            group_size,
            mode,
            ..
        } => Some(FusionKey::Quantized {
            bits: *bits,
            group_size: *group_size,
            mode: mode.clone(),
            has_bias: biases.is_some(),
        }),
        LinearWeights::Trellis(t) => {
            let rot_out = usize::from(t.rot_out);
            let has_osign = t.osign.is_some();
            if rot_out == 0
                || !t.out_features.is_multiple_of(rot_out)
                || !t.out_features.is_multiple_of(16)
                || (has_osign && !t.out_features.is_multiple_of(32))
                || t.words.shape().len() != 2
                || t.words.shape().first().copied() != Some(t.out_features)
            {
                return None;
            }
            Some(FusionKey::Trellis {
                code: t.code,
                in_features: t.in_features,
                rot_in: t.rot_in,
                rot_out: t.rot_out,
                has_isign: t.isign.is_some(),
                has_osign,
                osign_ndim: t.osign.as_ref().map(|o| o.shape().len()),
                isign_digest: t.isign_digest,
            })
        }
        LinearWeights::Plain8(p) => {
            let rot_out = usize::from(p.rot_out);
            let has_osign = p.osign.is_some();
            if rot_out == 0
                || !p.out_features.is_multiple_of(rot_out)
                || !p.out_features.is_multiple_of(16)
                || (has_osign && !p.out_features.is_multiple_of(32))
                || p.q.shape().len() != 2
                || p.q.shape().first().copied() != Some(p.out_features)
            {
                return None;
            }
            Some(FusionKey::Plain8 {
                in_features: p.in_features,
                rot_in: p.rot_in,
                rot_out: p.rot_out,
                has_isign: p.isign.is_some(),
                has_osign,
                osign_ndim: p.osign.as_ref().map(|o| o.shape().len()),
                isign_digest: p.isign_digest,
            })
        }
        LinearWeights::ConcatRows(_) => None,
    }
}

fn flatten_linears(items: Vec<LinearWeights>, out: &mut Vec<LinearWeights>) {
    for item in items {
        match item {
            LinearWeights::ConcatRows(parts) => flatten_linears(parts, out),
            other => out.push(other),
        }
    }
}

fn fuse_homogeneous_run(
    backend: &MlxBackend,
    run: Vec<LinearWeights>,
) -> Result<LinearWeights, ModelError> {
    if run.len() == 1 {
        let single = run
            .into_iter()
            .next()
            .ok_or_else(|| ModelError::InvalidShape("empty linear run".into()))?;
        let mut batch = backend.eval_batch();
        single.push_eval(&mut batch);
        batch.eval()?;
        return Ok(single);
    }

    if matches!(run.first(), Some(LinearWeights::Dense(_))) {
        let mut weights = Vec::with_capacity(run.len());
        for item in run {
            let LinearWeights::Dense(w) = item else {
                return Err(ModelError::InvalidShape(
                    "expected dense linear in homogeneous run".into(),
                ));
            };
            weights.push(w);
        }
        let fused_w = concat_axis(backend, &weights, 0)?;
        let mut batch = backend.eval_batch();
        batch.push(&fused_w);
        batch.eval()?;
        return Ok(LinearWeights::Dense(fused_w));
    }
    if matches!(run.first(), Some(LinearWeights::Trellis(_))) {
        return fuse_trellis_run(backend, run);
    }
    if matches!(run.first(), Some(LinearWeights::Plain8(_))) {
        return fuse_plain8_run(backend, run);
    }

    let mut weights = Vec::with_capacity(run.len());
    let mut scales = Vec::with_capacity(run.len());
    let mut biases = Vec::with_capacity(run.len());
    let mut spec: Option<(i32, i32, String, bool)> = None;

    for item in run {
        let LinearWeights::Quantized {
            weight,
            scales: sc,
            biases: bi,
            bits,
            group_size,
            mode,
        } = item
        else {
            return Err(ModelError::InvalidShape(
                "expected quantized linear in homogeneous run".into(),
            ));
        };
        if spec.is_none() {
            spec = Some((bits, group_size, mode, bi.is_some()));
        }
        weights.push(weight);
        scales.push(sc);
        if let Some(b) = bi {
            biases.push(b);
        }
    }

    let (bits, group_size, mode, has_b) =
        spec.ok_or_else(|| ModelError::InvalidShape("missing quant spec".into()))?;
    let fused_w = concat_axis(backend, &weights, 0)?;
    let fused_s = concat_axis(backend, &scales, 0)?;
    let fused_b = if has_b {
        Some(concat_axis(backend, &biases, 0)?)
    } else {
        None
    };

    let mut batch = backend.eval_batch();
    batch.push(&fused_w);
    batch.push(&fused_s);
    if let Some(b) = fused_b.as_ref() {
        batch.push(b);
    }
    batch.eval()?;

    Ok(LinearWeights::Quantized {
        weight: fused_w,
        scales: fused_s,
        biases: fused_b,
        bits,
        group_size,
        mode,
    })
}

/// Concatenates [`LinearWeights`] along the output-row dimension (`axis = 0`), evaluates the
/// fused buffers immediately, and drops the source tensors.
///
/// Homogeneous lists collapse into a single `Dense`, `Quantized`, `Trellis`, or `Plain8` matmul.
/// Heterogeneous lists (such as `oQ3e` / `oQ8e` / `oQh` layers with mixed bit-widths, group sizes,
/// or distinct input sign vectors) fuse every contiguous compatible run and return
/// [`LinearWeights::ConcatRows`].
pub fn fuse_linears_along_rows(
    backend: &MlxBackend,
    items: Vec<LinearWeights>,
) -> Result<LinearWeights, ModelError> {
    let mut flat = Vec::with_capacity(items.len());
    flatten_linears(items, &mut flat);
    if flat.is_empty() {
        return Err(ModelError::InvalidShape(
            "cannot fuse empty linear list".into(),
        ));
    }

    let mut groups: Vec<LinearWeights> = Vec::new();
    let mut current_run: Vec<LinearWeights> = Vec::new();
    let mut current_key: Option<FusionKey> = None;

    for item in flat {
        let key = linear_fusion_key(&item);
        if !current_run.is_empty() && (key.is_none() || key != current_key) {
            let finished = std::mem::take(&mut current_run);
            groups.push(fuse_homogeneous_run(backend, finished)?);
        }
        current_key = key;
        current_run.push(item);
    }
    if !current_run.is_empty() {
        groups.push(fuse_homogeneous_run(backend, current_run)?);
    }

    if groups.len() == 1 {
        return groups
            .into_iter()
            .next()
            .ok_or_else(|| ModelError::InvalidShape("empty fused group".into()));
    }
    Ok(LinearWeights::ConcatRows(groups))
}

/// Concatenates two stacked `MoE` [`SwitchLinearWeights`] (`gate` + `up`) along `axis = 1`
/// (`[num_experts, out_rows, in_packed]`), evaluates immediately, and drops the inputs.
pub fn fuse_switch_linears_along_rows(
    backend: &MlxBackend,
    first: SwitchLinearWeights,
    second: SwitchLinearWeights,
) -> Result<SwitchLinearWeights, ModelError> {
    match (first, second) {
        (SwitchLinearWeights::Dense(w1), SwitchLinearWeights::Dense(w2)) => {
            let weight = backend.concat2(&w1, &w2, 1)?;
            let mut batch = backend.eval_batch();
            batch.push(&weight);
            batch.eval()?;
            Ok(SwitchLinearWeights::Dense(weight))
        }
        (
            SwitchLinearWeights::Quantized {
                weight: w1,
                scales: s1,
                biases: b1,
                bits: bits1,
                group_size: gs1,
                mode: mode1,
            },
            SwitchLinearWeights::Quantized {
                weight: w2,
                scales: s2,
                biases: b2,
                bits: bits2,
                group_size: gs2,
                mode: mode2,
            },
        ) => {
            if bits1 != bits2 || gs1 != gs2 || mode1 != mode2 || b1.is_some() != b2.is_some() {
                return Err(ModelError::InvalidShape(
                    "mismatched quantization specs during switch linear fusion".into(),
                ));
            }
            let weight = backend.concat2(&w1, &w2, 1)?;
            let scales = backend.concat2(&s1, &s2, 1)?;
            let biases = match (b1, b2) {
                (Some(x), Some(y)) => Some(backend.concat2(&x, &y, 1)?),
                _ => None,
            };
            let mut batch = backend.eval_batch();
            batch.push(&weight);
            batch.push(&scales);
            if let Some(b) = biases.as_ref() {
                batch.push(b);
            }
            batch.eval()?;
            Ok(SwitchLinearWeights::Quantized {
                weight,
                scales,
                biases,
                bits: bits1,
                group_size: gs1,
                mode: mode1,
            })
        }
        (SwitchLinearWeights::Trellis(t1), SwitchLinearWeights::Trellis(t2)) => {
            fuse_trellis_switch_pair(backend, *t1, *t2)
        }
        _ => Err(ModelError::InvalidShape(
            "cannot fuse incompatible switch linear kinds".into(),
        )),
    }
}

fn concat_axis(backend: &MlxBackend, items: &[Tensor], axis: i32) -> Result<Tensor, ModelError> {
    if items.is_empty() {
        return Err(ModelError::InvalidShape("empty concat list".into()));
    }
    Ok(backend.concat_many(items, axis)?)
}

impl EmbeddingWeights {
    /// Looks up `1..=8` rows via zero-copy `mx::slice` + ONE batched `dequantize`, avoiding MLX's
    /// 50 MB command-buffer flush on `540 MB` vocab embeddings during speculative verify/draft.
    pub fn forward_small_batch(
        &self,
        backend: &MlxBackend,
        row_ids: &[i32],
    ) -> Result<Tensor, ModelError> {
        let l = i32::try_from(row_ids.len())
            .map_err(|_| ModelError::InvalidShape("batch len overflows i32".into()))?;
        if row_ids.len() == 1 {
            let row = self.forward_single(backend, row_ids[0])?;
            let h = i32::try_from(row.shape().get(1).copied().unwrap_or(0))
                .map_err(|_| ModelError::InvalidShape("embedding dim overflows i32".into()))?;
            return Ok(backend.reshape(&row, &[1, 1, h])?);
        }
        let mut w_rows = Vec::with_capacity(row_ids.len());
        let mut s_rows = Vec::with_capacity(row_ids.len());
        let mut b_rows = Vec::with_capacity(row_ids.len());
        let mut spec: Option<(i32, i32, &str)> = None;
        for &id in row_ids {
            let Some((wr, sr, br, gs, bits, mode)) = self.slice_quantized_row(backend, id)? else {
                let mut dense_rows = Vec::with_capacity(row_ids.len());
                for &rid in row_ids {
                    dense_rows.push(self.forward_single(backend, rid)?);
                }
                let cat = concat_axis(backend, &dense_rows, 0)?;
                let h = i32::try_from(cat.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("embedding dim overflows i32".into()))?;
                return Ok(backend.reshape(&cat, &[1, l, h])?);
            };
            spec = Some((gs, bits, mode));
            w_rows.push(wr);
            s_rows.push(sr);
            if let Some(b) = br {
                b_rows.push(b);
            }
        }
        let (group_size, bits, mode) =
            spec.ok_or_else(|| ModelError::InvalidShape("empty small-batch embedding".into()))?;
        let w_cat = concat_axis(backend, &w_rows, 0)?;
        let s_cat = concat_axis(backend, &s_rows, 0)?;
        let b_cat = if b_rows.len() == row_ids.len() {
            Some(concat_axis(backend, &b_rows, 0)?)
        } else {
            None
        };
        let flat = backend.dequantize_affine(
            &w_cat,
            &s_cat,
            b_cat.as_ref(),
            QuantArgs {
                group_size,
                bits,
                mode,
            },
        )?;
        let h = i32::try_from(flat.shape().get(1).copied().unwrap_or(0))
            .map_err(|_| ModelError::InvalidShape("embedding dim overflows i32".into()))?;
        Ok(backend.reshape(&flat, &[1, l, h])?)
    }

    /// Pushes underlying tensors onto `batch` to force eager resident GPU load from safetensors.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        match self {
            Self::Dense(w) => batch.push(w),
            Self::Quantized {
                weight,
                scales,
                biases,
                ..
            } => {
                batch.push(weight);
                batch.push(scales);
                if let Some(b) = biases.as_ref() {
                    batch.push(b);
                }
            }
            Self::Int8Row { q, rscale } => {
                batch.push(q);
                batch.push(rscale);
            }
            Self::PackedRow { words, rscale, .. } => {
                batch.push(words);
                batch.push(rscale);
            }
        }
    }
}

impl LinearWeights {
    /// Pushes underlying tensors onto `batch` to force eager resident GPU load from safetensors.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        match self {
            Self::Dense(w) => batch.push(w),
            Self::Quantized {
                weight,
                scales,
                biases,
                ..
            } => {
                batch.push(weight);
                batch.push(scales);
                if let Some(b) = biases.as_ref() {
                    batch.push(b);
                }
            }
            Self::Trellis(t) => t.push_eval(batch),
            Self::Plain8(p) => p.push_eval(batch),
            Self::ConcatRows(parts) => {
                for part in parts {
                    part.push_eval(batch);
                }
            }
        }
    }
}

impl SwitchLinearWeights {
    /// Pushes underlying tensors onto `batch` to force eager resident GPU load from safetensors.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        match self {
            Self::Dense(w) => batch.push(w),
            Self::Quantized {
                weight,
                scales,
                biases,
                ..
            } => {
                batch.push(weight);
                batch.push(scales);
                if let Some(b) = biases.as_ref() {
                    batch.push(b);
                }
            }
            Self::Trellis(t) => t.push_eval(batch),
            Self::TrellisMixed(tm) => tm.push_eval(batch),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use oxil_backend::{ComputeBackend, TensorShape};

    use super::*;
    use crate::weights::detect_pre_folded_norms;

    #[test]
    fn fuse_linears_groups_mixed_quant_specs_like_oq8e_and_oq3e_bit_exact() -> Result<(), ModelError>
    {
        let backend = oxil_backend::require_metal_backend!();
        let make_q =
            |rows: usize, gs: i32, bits: i32, seed: usize| -> Result<LinearWeights, ModelError> {
                #[allow(clippy::cast_precision_loss)]
                let vals: Vec<f32> = (0..rows * 256)
                    .map(|i| (((i.wrapping_mul(31).wrapping_add(seed)) % 97) as f32 - 48.0) * 0.01)
                    .collect();
                let raw = backend.tensor_from_f32(&vals, &TensorShape::new(vec![rows, 256]))?;
                let q = backend.quantize_affine(&raw, gs, bits)?;
                Ok(LinearWeights::Quantized {
                    weight: q.weight,
                    scales: q.scales,
                    biases: Some(q.biases),
                    bits,
                    group_size: gs,
                    mode: "affine".to_owned(),
                })
            };

        // Mirrors oQ8e-mtp GDN: qkv (8b/gs64) + z/b/a (8b/gs128) -> collapses into 2 groups.
        let proj_qkv = make_q(32, 64, 8, 1)?;
        let proj_z = make_q(16, 128, 8, 2)?;
        let proj_b = make_q(8, 128, 8, 3)?;
        let proj_a = make_q(8, 128, 8, 4)?;
        #[allow(clippy::cast_precision_loss)]
        let x_vals: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.005).collect();
        let input = backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![1, 1, 256]))?;

        let expected = backend.concat_many(
            &[
                proj_qkv.forward(&backend, &input)?,
                proj_z.forward(&backend, &input)?,
                proj_b.forward(&backend, &input)?,
                proj_a.forward(&backend, &input)?,
            ],
            -1,
        )?;
        let fused = fuse_linears_along_rows(&backend, vec![proj_qkv, proj_z, proj_b, proj_a])?;
        assert_eq!(fused.out_rows(), 64);
        assert!(matches!(fused, LinearWeights::ConcatRows(ref groups) if groups.len() == 2));
        let got = fused.forward(&backend, &input)?;
        let diff = backend.rel_l2_diff(&got, &expected)?;
        assert!(diff < 1e-6, "mixed linear fusion rel_l2={diff}");
        Ok(())
    }

    #[test]
    fn detect_pre_folded_norms_distinguishes_mlx_lm_from_hf_layouts() {
        let mlx_lm: HashMap<String, String> = [
            ("model.layers.0.attn_hyper_connection.hc_norm.weight", "s0"),
            (
                "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                "s0",
            ),
            (
                "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
                "s0",
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
        assert!(detect_pre_folded_norms(&mlx_lm));

        let hf_vlm: HashMap<String, String> = [
            (
                "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
                "s0",
            ),
            (
                "language_model.model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                "s0",
            ),
            (
                "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
                "s0",
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
        assert!(!detect_pre_folded_norms(&hf_vlm));

        let dflash: HashMap<String, String> = [("layers.0.input_layernorm.weight", "s0")]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        assert!(!detect_pre_folded_norms(&dflash));
    }
}
