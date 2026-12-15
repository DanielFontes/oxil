//! Runtime GPU tensor representations for FITQ trellis and `plain8` projections.
//!
//! Kept in `fitq::weights` and boxed inside [`crate::LinearWeights`] /
//! [`crate::SwitchLinearWeights`] so affine and dense hot paths incur zero enum bloat.

use oxil_backend::{
    EvalBatch, FitqPlain8LinearParams, FitqSwitchProj, FitqTrellisLinearParams, MlxBackend, Tensor,
};

use crate::ModelError;
use crate::fitq::code::TrellisCode;
use crate::weights::{LinearWeights, SwitchLinearWeights};

/// Distinct Metal shader specialization signature collected per layer for boot warmup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum TrellisWarmupSig {
    /// Dense FITQ trellis linear projection (`op_trellis_qmv` / `op_trellis_gemm`).
    Linear {
        code: TrellisCode,
        rot_in: u16,
        rot_out: u16,
    },
    /// Dense FITQ `plain8` linear projection (`op_fitq_plain8_{qmv,gemm}`).
    Plain8 { rot_in: u16, rot_out: u16 },
    /// Stacked `MoE` FITQ trellis projection (`op_trellis_moe_{routed_decode,prefill}`).
    Switch {
        code: TrellisCode,
        rot_in: u16,
        rot_out: u16,
        shared_isign: bool,
        is_mixed: bool,
    },
}

/// Computes a 32-byte `blake3` digest over a slice of little-endian `u32` sign words.
#[must_use]
pub fn hash_u32_slice_blake3(words: &[u32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for &w in words {
        hasher.update(&w.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Computes a 32-byte `blake3` digest directly over raw little-endian `u32` sign bytes.
#[must_use]
pub fn hash_sign_bytes_blake3(raw: &[u8]) -> [u8; 32] {
    *blake3::hash(raw).as_bytes()
}

/// Dense FITQ trellis-coded linear projection (`oQh` v2 or native `.fitq` `packed`).
pub struct TrellisLinear {
    /// FITQ trellis code (`t2`..`t6`).
    pub code: TrellisCode,
    /// Output feature dimension `N`.
    pub out_features: usize,
    /// Input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1..=4096`, `1` = unrotated).
    pub rot_in: u16,
    /// Output Hadamard block size (`1..=128`, `1` = unrotated).
    pub rot_out: u16,
    /// `U32` kernel-repacked trellis words (`[N, K*W/256]` when divisible, else flat `[N/16 * K/16 * W]`).
    pub words: Tensor,
    /// `F32` `[N]` effective row scale (`f16_to_f32(s_row) * unit`, no `rsqrt(rot)` folded).
    pub rscale: Tensor,
    /// `U32` LSB-first input sign words (`None` when `rot_in == 1`).
    pub isign: Option<Tensor>,
    /// `U32` LSB-first output sign words (`None` when `rot_out == 1`).
    pub osign: Option<Tensor>,
    /// 32-byte `blake3` digest of `isign` bytes (`[0; 32]` when `isign` is `None`) for safe row fusion.
    pub isign_digest: [u8; 32],
}

impl TrellisLinear {
    /// Pushes all backing tensors onto `batch` for eager Metal residency.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        batch.push(&self.words);
        batch.push(&self.rscale);
        if let Some(ref s) = self.isign {
            batch.push(s);
        }
        if let Some(ref s) = self.osign {
            batch.push(s);
        }
    }

    /// Borrows Metal kernel parameters for this projection.
    #[must_use]
    pub fn as_backend_params(&self) -> FitqTrellisLinearParams<'_> {
        FitqTrellisLinearParams {
            words: &self.words,
            rscale: &self.rscale,
            isign: self.isign.as_ref(),
            osign: self.osign.as_ref(),
            out_features: self.out_features,
            in_features: self.in_features,
            code_id: self.code.code_id(),
            rot_in: i32::from(self.rot_in),
            rot_out: i32::from(self.rot_out),
        }
    }
}

/// Dense FITQ `plain8` rotated unsigned-8-bit linear projection (`s_row * (u8 - 128)`, §5.2).
pub struct Plain8Linear {
    /// Output feature dimension `N`.
    pub out_features: usize,
    /// Input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1..=4096`).
    pub rot_in: u16,
    /// Output Hadamard block size (`1..=128`).
    pub rot_out: u16,
    /// `U8` `[N, K]` quantized rotated weights.
    pub q: Tensor,
    /// `F32` `[N]` row scale (`f16_to_f32(s_row)`).
    pub rscale: Tensor,
    /// `U32` LSB-first input sign words (`None` when `rot_in == 1`).
    pub isign: Option<Tensor>,
    /// `U32` LSB-first output sign words (`None` when `rot_out == 1`).
    pub osign: Option<Tensor>,
    /// 32-byte `blake3` digest of `isign` bytes for safe row fusion.
    pub isign_digest: [u8; 32],
}

impl Plain8Linear {
    /// Pushes all backing tensors onto `batch` for eager Metal residency.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        batch.push(&self.q);
        batch.push(&self.rscale);
        if let Some(ref s) = self.isign {
            batch.push(s);
        }
        if let Some(ref s) = self.osign {
            batch.push(s);
        }
    }

    /// Borrows Metal kernel parameters for this `plain8` projection.
    #[must_use]
    pub fn as_backend_params(&self) -> FitqPlain8LinearParams<'_> {
        FitqPlain8LinearParams {
            q: &self.q,
            rscale: &self.rscale,
            isign: self.isign.as_ref(),
            osign: self.osign.as_ref(),
            rot_in: i32::from(self.rot_in),
            rot_out: i32::from(self.rot_out),
        }
    }
}

/// Homogeneous stacked `MoE` trellis projection (all `E` experts share one [`TrellisCode`], e.g. `oQh` v2).
pub struct TrellisSwitchLinear {
    /// Shared FITQ trellis code across all `num_experts`.
    pub code: TrellisCode,
    /// Number of routed experts `E`.
    pub num_experts: usize,
    /// Per-expert output feature dimension `N`.
    pub out_features: usize,
    /// Per-expert input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1..=4096`).
    pub rot_in: u16,
    /// Output Hadamard block size (`1..=128`).
    pub rot_out: u16,
    /// `U32` `[E, N, K*W/256]` pre-repacked trellis words.
    pub words: Tensor,
    /// `F32` `[E, N]` effective row scales.
    pub rscale: Tensor,
    /// `U32` input sign words: 2D `[K/rot_in, rot_in/32]` when `shared_isign`, else 3D `[E, K/rot_in, rot_in/32]`.
    pub isign: Option<Tensor>,
    /// `U32` `[E, N/rot_out, rot_out/32]` output sign words (`None` when `rot_out == 1`).
    pub osign: Option<Tensor>,
    /// `true` when one 2D `isign` is shared across all `E` experts (e.g. `gate_up_proj`).
    pub shared_isign: bool,
    /// 32-byte `blake3` digest of `isign` bytes for safe switch-linear row fusion.
    pub isign_digest: [u8; 32],
}

impl TrellisSwitchLinear {
    /// Pushes all backing tensors onto `batch` for eager Metal residency.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        batch.push(&self.words);
        batch.push(&self.rscale);
        if let Some(ref s) = self.isign {
            batch.push(s);
        }
        if let Some(ref s) = self.osign {
            batch.push(s);
        }
    }

    /// Borrows Metal kernel parameters for this homogeneous stacked expert projection.
    #[must_use]
    pub fn as_switch_proj(&self) -> FitqSwitchProj<'_> {
        FitqSwitchProj {
            words: &self.words,
            rscale: &self.rscale,
            isign: self.isign.as_ref(),
            osign: self.osign.as_ref(),
            out_features: self.out_features,
            in_features: self.in_features,
            rot_in: i32::from(self.rot_in),
            rot_out: i32::from(self.rot_out),
            shared_isign: self.shared_isign,
            code_id: self.code.code_id(),
            mixed: None,
        }
    }
}

/// Heterogeneous stacked `MoE` trellis projection where individual experts may use different FITQ
/// codes (`t2`..`t6`, FITQ §8.2 `--quality max`).
pub struct TrellisMixedSwitchLinear {
    /// Number of routed experts `E`.
    pub num_experts: usize,
    /// Per-expert output feature dimension `N`.
    pub out_features: usize,
    /// Per-expert input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1..=4096`).
    pub rot_in: u16,
    /// Output Hadamard block size (`1..=128`).
    pub rot_out: u16,
    /// Per-expert FITQ code (`len == num_experts`).
    pub expert_codes: Vec<TrellisCode>,
    /// Prefix-sum offsets in `u32` elements into `words` (`len == num_experts + 1`).
    pub word_offsets: Vec<u64>,
    /// Resident `U8 [E]` GPU copy of `expert_codes` (code IDs `0..=6`) for zero-alloc dispatch.
    pub expert_codes_gpu: Tensor,
    /// Resident `I64 [E + 1]` GPU copy of `word_offsets` for zero-alloc dispatch.
    pub word_offsets_gpu: Tensor,
    /// Flat `U32` slab holding repacked words for all `E` experts contiguously.
    pub words: Tensor,
    /// `F32` `[E, N]` effective row scales.
    pub rscale: Tensor,
    /// `U32` input sign words (2D shared or 3D per-expert).
    pub isign: Option<Tensor>,
    /// `U32` `[E, N/rot_out, rot_out/32]` output sign words (`None` when `rot_out == 1`).
    pub osign: Option<Tensor>,
    /// `true` when `isign` is 2D shared across all experts.
    pub shared_isign: bool,
}

impl TrellisMixedSwitchLinear {
    /// Pushes all backing tensors onto `batch` for eager Metal residency.
    pub fn push_eval(&self, batch: &mut EvalBatch) {
        batch.push(&self.words);
        batch.push(&self.rscale);
        batch.push(&self.expert_codes_gpu);
        batch.push(&self.word_offsets_gpu);
        if let Some(ref s) = self.isign {
            batch.push(s);
        }
        if let Some(ref s) = self.osign {
            batch.push(s);
        }
    }

    /// Borrows Metal kernel parameters for this heterogeneous per-expert projection.
    #[must_use]
    pub fn as_switch_proj(&self) -> FitqSwitchProj<'_> {
        FitqSwitchProj {
            words: &self.words,
            rscale: &self.rscale,
            isign: self.isign.as_ref(),
            osign: self.osign.as_ref(),
            out_features: self.out_features,
            in_features: self.in_features,
            rot_in: i32::from(self.rot_in),
            rot_out: i32::from(self.rot_out),
            shared_isign: self.shared_isign,
            code_id: 0,
            mixed: Some((&self.expert_codes_gpu, &self.word_offsets_gpu)),
        }
    }
}

/// Fuses a homogeneous run of compatible [`TrellisLinear`] projections along output rows (`axis = 0`).
pub(crate) fn fuse_trellis_run(
    backend: &MlxBackend,
    run: Vec<LinearWeights>,
) -> Result<LinearWeights, ModelError> {
    let mut iter = run.into_iter();
    let Some(LinearWeights::Trellis(first)) = iter.next() else {
        return Err(ModelError::InvalidShape(
            "expected trellis linear in homogeneous run".into(),
        ));
    };
    let mut total_out = first.out_features;
    let code = first.code;
    let in_features = first.in_features;
    let rot_in = first.rot_in;
    let rot_out = first.rot_out;
    let isign = first.isign;
    let isign_digest = first.isign_digest;
    let mut words = vec![first.words];
    let mut rscales = vec![first.rscale];
    let mut osigns: Vec<Tensor> = first.osign.into_iter().collect();

    for item in iter {
        let LinearWeights::Trellis(t) = item else {
            return Err(ModelError::InvalidShape(
                "expected trellis linear in homogeneous run".into(),
            ));
        };
        total_out = total_out.checked_add(t.out_features).ok_or_else(|| {
            ModelError::InvalidShape("fused trellis out_features overflow".into())
        })?;
        words.push(t.words);
        rscales.push(t.rscale);
        if let Some(os) = t.osign {
            osigns.push(os);
        }
    }
    let fused_words = backend.concat_many(&words, 0)?;
    let fused_rscale = backend.concat_many(&rscales, 0)?;
    let fused_osign = if osigns.is_empty() {
        None
    } else {
        Some(backend.concat_many(&osigns, 0)?)
    };
    let fused = TrellisLinear {
        code,
        out_features: total_out,
        in_features,
        rot_in,
        rot_out,
        words: fused_words,
        rscale: fused_rscale,
        isign,
        osign: fused_osign,
        isign_digest,
    };
    let mut batch = backend.eval_batch();
    fused.push_eval(&mut batch);
    batch.eval()?;
    Ok(LinearWeights::Trellis(Box::new(fused)))
}

/// Fuses a homogeneous run of compatible [`Plain8Linear`] projections along output rows (`axis = 0`).
pub(crate) fn fuse_plain8_run(
    backend: &MlxBackend,
    run: Vec<LinearWeights>,
) -> Result<LinearWeights, ModelError> {
    let mut iter = run.into_iter();
    let Some(LinearWeights::Plain8(first)) = iter.next() else {
        return Err(ModelError::InvalidShape(
            "expected plain8 linear in homogeneous run".into(),
        ));
    };
    let mut total_out = first.out_features;
    let in_features = first.in_features;
    let rot_in = first.rot_in;
    let rot_out = first.rot_out;
    let isign = first.isign;
    let isign_digest = first.isign_digest;
    let mut qs = vec![first.q];
    let mut rscales = vec![first.rscale];
    let mut osigns: Vec<Tensor> = first.osign.into_iter().collect();

    for item in iter {
        let LinearWeights::Plain8(p) = item else {
            return Err(ModelError::InvalidShape(
                "expected plain8 linear in homogeneous run".into(),
            ));
        };
        total_out = total_out
            .checked_add(p.out_features)
            .ok_or_else(|| ModelError::InvalidShape("fused plain8 out_features overflow".into()))?;
        qs.push(p.q);
        rscales.push(p.rscale);
        if let Some(os) = p.osign {
            osigns.push(os);
        }
    }
    let fused_q = backend.concat_many(&qs, 0)?;
    let fused_rscale = backend.concat_many(&rscales, 0)?;
    let fused_osign = if osigns.is_empty() {
        None
    } else {
        Some(backend.concat_many(&osigns, 0)?)
    };
    let fused = Plain8Linear {
        out_features: total_out,
        in_features,
        rot_in,
        rot_out,
        q: fused_q,
        rscale: fused_rscale,
        isign,
        osign: fused_osign,
        isign_digest,
    };
    let mut batch = backend.eval_batch();
    fused.push_eval(&mut batch);
    batch.eval()?;
    Ok(LinearWeights::Plain8(Box::new(fused)))
}

/// Fuses two compatible stacked `MoE` [`TrellisSwitchLinear`] projections along `axis = 1`.
pub(crate) fn fuse_trellis_switch_pair(
    backend: &MlxBackend,
    t1: TrellisSwitchLinear,
    t2: TrellisSwitchLinear,
) -> Result<SwitchLinearWeights, ModelError> {
    let rot_out = usize::from(t1.rot_out);
    let has_osign = t1.osign.is_some();
    if t1.code != t2.code
        || t1.num_experts != t2.num_experts
        || t1.in_features != t2.in_features
        || t1.rot_in != t2.rot_in
        || t1.rot_out != t2.rot_out
        || t1.shared_isign != t2.shared_isign
        || t1.isign.is_some() != t2.isign.is_some()
        || t1.isign_digest != t2.isign_digest
        || has_osign != t2.osign.is_some()
        || t1.words.shape().len() != 3
        || t2.words.shape().len() != 3
        || rot_out == 0
        || !t1.out_features.is_multiple_of(rot_out)
        || !t2.out_features.is_multiple_of(rot_out)
        || !t1.out_features.is_multiple_of(16)
        || !t2.out_features.is_multiple_of(16)
        || (has_osign
            && (!t1.out_features.is_multiple_of(32) || !t2.out_features.is_multiple_of(32)))
    {
        return Err(ModelError::InvalidShape(
            "incompatible trellis switch linears during row fusion".into(),
        ));
    }
    let total_out = t1
        .out_features
        .checked_add(t2.out_features)
        .ok_or_else(|| {
            ModelError::InvalidShape("fused switch trellis out_features overflow".into())
        })?;
    let words = backend.concat2(&t1.words, &t2.words, 1)?;
    let rscale = backend.concat2(&t1.rscale, &t2.rscale, 1)?;
    let osign = match (t1.osign, t2.osign) {
        (Some(o1), Some(o2)) => Some(backend.concat2(&o1, &o2, 1)?),
        _ => None,
    };
    let fused = TrellisSwitchLinear {
        code: t1.code,
        num_experts: t1.num_experts,
        out_features: total_out,
        in_features: t1.in_features,
        rot_in: t1.rot_in,
        rot_out: t1.rot_out,
        words,
        rscale,
        isign: t1.isign,
        osign,
        shared_isign: t1.shared_isign,
        isign_digest: t1.isign_digest,
    };
    let mut batch = backend.eval_batch();
    fused.push_eval(&mut batch);
    batch.eval()?;
    Ok(SwitchLinearWeights::Trellis(Box::new(fused)))
}
