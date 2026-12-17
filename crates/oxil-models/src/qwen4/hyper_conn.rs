//! Qwen4 multi-stream Hyper-Connection (`GatedResidual`) blocks with Metal fusions.

use oxil_backend::{HcDecodeWeights, HcPendingWrite, MlxBackend, Tensor};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::fitq::TrellisWarmupSig;
use crate::weights::{LinearWeights, WeightStore};
use crate::weights_fuse::fuse_linears_along_rows;

/// Multi-stream Hyper-Connection residual mixer and optional fused branch injector.
pub struct GatedResidual {
    pub(super) hc_count: usize,
    pub(super) hidden_size: usize,
    pub(super) hc_lowrank: usize,
    pub(super) eps: f32,
    pub(super) hc_norm: Tensor,
    /// Either standalone `input_mix_weight_down` (`use_combine = false`) or fused
    /// `[input_mix_weight_down ; block_inject_weight]` (`use_combine = true`).
    pub(super) down_proj: LinearWeights,
    pub(super) has_fused_inject: bool,
    pub(super) input_mix_weight_up: LinearWeights,
}

/// Prepared Hyper-Connection input tensors for one sub-block (attention or `MoE`).
pub struct PreparedResidual {
    /// Mixed single-stream input `[B, L, hidden_size]` fed to the sub-block.
    pub mixed_input: Tensor,
    /// Per-stream injection gates `[B, L, hc_count]`.
    pub injection_weights: Tensor,
}

impl GatedResidual {
    /// Loads Hyper-Connection weights under `prefix`, fusing `down + inject` when `use_combine`.
    pub fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
        use_combine: bool,
    ) -> Result<Self, ModelError> {
        let hc_norm = store.take_zero_centered_norm(&format!("{prefix}.hc_norm.weight"))?;
        let down = store.take_linear(&format!("{prefix}.input_mix_weight_down"), quant)?;
        let input_mix_weight_up =
            store.take_linear(&format!("{prefix}.input_mix_weight_up"), quant)?;
        let (hc_lowrank, down_proj, has_fused_inject) = if use_combine {
            let inject_prefix = format!("{prefix}.block_inject_weight");
            if store.has_linear(&inject_prefix) {
                let hc_lowrank = down.out_rows();
                let inject = store.take_linear(&inject_prefix, quant)?;
                (
                    hc_lowrank,
                    fuse_linears_along_rows(backend, vec![down, inject])?,
                    true,
                )
            } else {
                // `mlx-lm` checkpoints (`3bit-text`, `4bit-text`, `3bit`) pre-fuse
                // `[input_mix_weight_down ; block_inject_weight]` into `input_mix_weight_down`.
                let total_rows = down.out_rows();
                if total_rows <= config.hc_count {
                    return Err(ModelError::MissingWeight(format!("{inject_prefix}.weight")));
                }
                let mut ev = backend.eval_batch();
                down.push_eval(&mut ev);
                ev.eval()?;
                (total_rows - config.hc_count, down, true)
            }
        } else {
            (down.out_rows(), down, false)
        };

        Ok(Self {
            hc_count: config.hc_count,
            hidden_size: config.hidden_size,
            hc_lowrank,
            eps: config.rms_norm_eps,
            hc_norm,
            down_proj,
            has_fused_inject,
            input_mix_weight_up,
        })
    }

    /// Mixes `hc_count` streams down to a single `[B, L, hidden_size]` representation.
    #[allow(clippy::cast_precision_loss)]
    pub fn mix_only(
        &self,
        backend: &MlxBackend,
        hyper_input: &Tensor,
    ) -> Result<Tensor, ModelError> {
        let hc = to_i32(self.hc_count)?;
        let h = to_i32(self.hidden_size)?;
        let normed =
            backend.zero_centered_rms_norm_metal(hyper_input, &self.hc_norm, h, self.eps)?;
        let down = self.down_proj.forward(backend, &normed)?;
        let mix = backend.silu(&backend.scale(&down, 1.0 / (self.hc_count as f32))?)?;
        let up = self.input_mix_weight_up.forward(backend, &mix)?;
        Ok(backend.hc_mix_streams(&up, &normed, hc)?)
    }

    /// Fuses residual injection `(branch, inj)` into `hyper_input` with `hc_norm`, saving one
    /// full `[B, L, HC*H]` DRAM roundtrip per prefill sub-block (`-1.26 GB` per 1K chunk).
    pub fn prepare_with_inject(
        &self,
        backend: &MlxBackend,
        hyper_input: &Tensor,
        branch: &Tensor,
        injection_weights: &Tensor,
    ) -> Result<(Tensor, PreparedResidual), ModelError> {
        if !self.has_fused_inject {
            return Err(ModelError::MissingWeight("block_inject_weight".into()));
        }
        let hc = to_i32(self.hc_count)?;
        let down_dim = to_i32(self.hc_lowrank)?;
        let (updated, normed) = backend.hc_inject_and_norm(
            hyper_input,
            branch,
            injection_weights,
            &self.hc_norm,
            self.eps,
        )?;
        let raw_down_inj = self.down_proj.forward(backend, &normed)?;
        let (mix, next_inj) = backend.hc_down_silu_inject(&raw_down_inj, down_dim, hc)?;
        let up = self.input_mix_weight_up.forward(backend, &mix)?;
        let mixed_input = backend.hc_mix_streams(&up, &normed, hc)?;
        Ok((
            updated,
            PreparedResidual {
                mixed_input,
                injection_weights: next_inj,
            },
        ))
    }

    /// Mixes streams and computes per-stream injection weights in fused Metal launches.
    pub fn prepare(
        &self,
        backend: &MlxBackend,
        hyper_input: &Tensor,
    ) -> Result<PreparedResidual, ModelError> {
        if !self.has_fused_inject {
            return Err(ModelError::MissingWeight("block_inject_weight".into()));
        }
        let hc = to_i32(self.hc_count)?;
        let h = to_i32(self.hidden_size)?;
        let down_dim = to_i32(self.hc_lowrank)?;

        let normed =
            backend.zero_centered_rms_norm_metal(hyper_input, &self.hc_norm, h, self.eps)?;
        let raw_down_inj = self.down_proj.forward(backend, &normed)?;
        let (mix, injection_weights) = backend.hc_down_silu_inject(&raw_down_inj, down_dim, hc)?;
        let up = self.input_mix_weight_up.forward(backend, &mix)?;
        let mixed_input = backend.hc_mix_streams(&up, &normed, hc)?;
        Ok(PreparedResidual {
            mixed_input,
            injection_weights,
        })
    }

    /// Mixes streams and computes per-stream injection weights for 1-token decode,
    /// folding an optional pending `(branch, inj)` write into the 2-launch Metal HC kernel.
    pub fn prepare_decode(
        &self,
        backend: &MlxBackend,
        hyper_input: &Tensor,
        pending: Option<&(Tensor, Tensor)>,
    ) -> Result<(Tensor, PreparedResidual), ModelError> {
        if !self.has_fused_inject {
            return Err(ModelError::MissingWeight("block_inject_weight".into()));
        }
        if matches!(hyper_input.shape().as_slice(), [1, 1..=8, _])
            && let Some(weights) = self.fused_decode_weights(true)?
        {
            let pw = pending.map(|(branch, inj)| HcPendingWrite {
                branch,
                injection_weights: inj,
                emit_updated_hyper: true,
            });
            let out = backend.hc_decode_fused(hyper_input, pw.as_ref(), &weights)?;
            return Ok((
                out.updated_hyper,
                PreparedResidual {
                    mixed_input: out.mixed_input,
                    injection_weights: out.injection_weights,
                },
            ));
        }
        match pending {
            Some((branch, inj)) => self.prepare_with_inject(backend, hyper_input, branch, inj),
            None => Ok((hyper_input.clone(), self.prepare(backend, hyper_input)?)),
        }
    }

    /// Mixes `hc_count` streams for 1-token decode, folding an optional pending write without
    /// materializing the updated `hyper` tensor (used by the final `hyper_connection_mixer`).
    pub fn mix_only_decode(
        &self,
        backend: &MlxBackend,
        hyper_input: &Tensor,
        pending: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor, ModelError> {
        if matches!(hyper_input.shape().as_slice(), [1, 1..=8, _])
            && let Some(weights) = self.fused_decode_weights(false)?
        {
            let pw = pending.map(|(branch, inj)| HcPendingWrite {
                branch,
                injection_weights: inj,
                emit_updated_hyper: false,
            });
            let out = backend.hc_decode_fused(hyper_input, pw.as_ref(), &weights)?;
            return Ok(out.mixed_input);
        }
        let updated = match pending {
            Some((branch, inj)) => Self::inject(backend, hyper_input, branch, inj)?,
            None => hyper_input.clone(),
        };
        self.mix_only(backend, &updated)
    }

    /// Injects `branch` `[B, L, hidden_size]` back into `hyper_input` via a 1-launch Metal kernel.
    pub fn inject(
        backend: &MlxBackend,
        hyper_input: &Tensor,
        branch: &Tensor,
        injection_weights: &Tensor,
    ) -> Result<Tensor, ModelError> {
        Ok(backend.hc_inject(hyper_input, branch, injection_weights)?)
    }

    fn fused_decode_weights(
        &self,
        has_inject: bool,
    ) -> Result<Option<HcDecodeWeights<'_>>, ModelError> {
        if self.hc_count != 4
            || self.hidden_size == 0
            || !self.hidden_size.is_multiple_of(512)
            || self.hc_lowrank != 256
        {
            return Ok(None);
        }
        let (Some((dw, ds, db, bits_d, gs_d)), Some((uw, us, ub, bits_u, gs_u))) = (
            self.down_proj.as_quantized_affine(),
            self.input_mix_weight_up.as_quantized_affine(),
        ) else {
            return Ok(None);
        };
        if !matches!(bits_d, 2 | 3 | 4 | 5 | 6 | 8)
            || !matches!(bits_u, 2 | 3 | 4 | 5 | 6 | 8)
            || !matches!(gs_d, 32 | 64 | 128)
            || !matches!(gs_u, 32 | 64 | 128)
            || (self.hidden_size / 256) > (self.hc_lowrank / 32)
        {
            return Ok(None);
        }
        Ok(Some(HcDecodeWeights {
            hc_norm: &self.hc_norm,
            down_w: dw,
            down_s: ds,
            down_b: db,
            up_w: uw,
            up_s: us,
            up_b: ub,
            hidden_size: to_i32(self.hidden_size)?,
            lowrank_dim: to_i32(self.hc_lowrank)?,
            has_inject,
            eps: self.eps,
            bits_down: bits_d,
            gs_down: gs_d,
            bits_up: bits_u,
            gs_up: gs_u,
        }))
    }

    pub(super) fn register_resident(&self, backend: &MlxBackend) {
        self.down_proj.register_resident(backend);
        self.input_mix_weight_up.register_resident(backend);
    }

    pub(super) fn collect_trellis_signatures(&self, out: &mut Vec<TrellisWarmupSig>) {
        self.down_proj.collect_trellis_signatures(out);
        self.input_mix_weight_up.collect_trellis_signatures(out);
    }
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
