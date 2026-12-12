//! Load-time quantized weight fusion with per-layer GPU cache draining (64 GB RAM safe).

use oxil_backend::{EvalBatch, MlxBackend, QuantArgs, Tensor};

use crate::ModelError;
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
        }
    }
}

/// Concatenates homogeneous [`LinearWeights`] along the output-row dimension (`axis = 0`),
/// evaluates the fused buffers immediately, and drops the source tensors.
pub(crate) fn fuse_linears_along_rows(
    backend: &MlxBackend,
    items: Vec<LinearWeights>,
) -> Result<LinearWeights, ModelError> {
    if items.is_empty() {
        return Err(ModelError::InvalidShape(
            "cannot fuse empty linear list".into(),
        ));
    }
    if items.len() == 1 {
        return items
            .into_iter()
            .next()
            .ok_or_else(|| ModelError::InvalidShape("empty linear list".into()));
    }

    let first_is_dense = matches!(items.first(), Some(LinearWeights::Dense(_)));
    if first_is_dense {
        let mut weights = Vec::with_capacity(items.len());
        for item in items {
            match item {
                LinearWeights::Dense(w) => weights.push(w),
                LinearWeights::Quantized { .. } => {
                    return Err(ModelError::InvalidShape(
                        "cannot fuse dense and quantized linears".into(),
                    ));
                }
            }
        }
        let fused_w = concat_axis(backend, &weights, 0)?;
        let mut batch = backend.eval_batch();
        batch.push(&fused_w);
        batch.eval()?;
        return Ok(LinearWeights::Dense(fused_w));
    }

    let mut weights = Vec::with_capacity(items.len());
    let mut scales = Vec::with_capacity(items.len());
    let mut biases = Vec::with_capacity(items.len());
    let mut spec: Option<(i32, i32, String, bool)> = None;

    for item in items {
        match item {
            LinearWeights::Quantized {
                weight,
                scales: sc,
                biases: bi,
                bits,
                group_size,
                mode,
            } => {
                let has_b = bi.is_some();
                if let Some((sb, sgs, ref sm, shb)) = spec {
                    if sb != bits || sgs != group_size || sm != &mode || shb != has_b {
                        return Err(ModelError::InvalidShape(
                            "mismatched quantization specs during linear fusion".into(),
                        ));
                    }
                } else {
                    spec = Some((bits, group_size, mode, has_b));
                }
                weights.push(weight);
                scales.push(sc);
                if let Some(b) = bi {
                    biases.push(b);
                }
            }
            LinearWeights::Dense(_) => {
                return Err(ModelError::InvalidShape(
                    "cannot fuse quantized and dense linears".into(),
                ));
            }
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

/// Concatenates two stacked `MoE` [`SwitchLinearWeights`] (`gate` + `up`) along `axis = 1`
/// (`[num_experts, out_rows, in_packed]`), evaluates immediately, and drops the inputs.
pub(crate) fn fuse_switch_linears_along_rows(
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
        _ => Err(ModelError::InvalidShape(
            "cannot fuse dense and quantized switch linears".into(),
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
        }
    }
}
