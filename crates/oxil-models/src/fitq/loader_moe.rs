//! Per-expert FITQ §8.2 `MoE` routed projection loader (`TrellisSwitchLinear` / `TrellisMixedSwitchLinear`).
//!
//! Streams all `E` experts directly from zero-copy mmap bytes into one preallocated contiguous slab
//! (zero per-expert temporary GPU allocations), selecting homogeneous `TrellisSwitchLinear` when
//! every expert shares one code and heterogeneous `TrellisMixedSwitchLinear` when codes mix (`t2..t6`).

use oxil_backend::{ComputeBackend, RawDType, TensorShape};

use crate::ModelError;
use crate::fitq::container::FitqTensorKind;
use crate::fitq::loader::{
    FitqWeightSource, decode_f16_scales, repack_streams_into_le_bytes, to_u16,
    validate_metal_rotations,
};
use crate::fitq::weights::{TrellisMixedSwitchLinear, TrellisSwitchLinear, hash_sign_bytes_blake3};
use crate::weights::SwitchLinearWeights;

impl FitqWeightSource {
    #[allow(clippy::too_many_lines)]
    pub(super) fn load_expert_group(
        &self,
        experts_prefix: &str,
        suffix: &str,
        num_experts: usize,
    ) -> Result<SwitchLinearWeights, ModelError> {
        if num_experts == 0 {
            return Err(ModelError::InvalidShape(format!(
                "{experts_prefix}: num_experts must be >= 1"
            )));
        }
        let mut keys = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            keys.push(format!("{experts_prefix}.{e}.{suffix}"));
        }
        let first_rec = self
            .file
            .header()
            .tensors
            .get(&keys[0])
            .ok_or_else(|| ModelError::MissingWeight(keys[0].clone()))?;
        if matches!(first_rec.kind, FitqTensorKind::Exact { .. }) {
            let mut tensors = Vec::with_capacity(num_experts);
            for k in &keys {
                let t = self.take_tensor(k)?;
                tensors.push(self.backend.expand_dims(&t, 0)?);
            }
            let stacked = self.backend.concat_many(&tensors, 0)?;
            let mut ev = self.backend.eval_batch();
            ev.push(&stacked);
            ev.eval()?;
            return Ok(SwitchLinearWeights::Dense(stacked));
        }

        let [n_rows, k_cols] = first_rec.shape.as_slice() else {
            return Err(ModelError::InvalidShape(format!(
                "FITQ expert '{}' must be 2D, got {:?}",
                keys[0], first_rec.shape
            )));
        };
        let (n_rows, k_cols) = (*n_rows, *k_cols);
        let FitqTensorKind::Packed {
            rot_in, rot_out, ..
        } = first_rec.kind
        else {
            return Err(ModelError::UnsupportedFormat(format!(
                "FITQ routed expert '{}' must be `packed` or `exact`",
                keys[0]
            )));
        };
        validate_metal_rotations(rot_in, rot_out, &keys[0])?;
        let rot_in_u16 = to_u16(rot_in, "rot_in")?;
        let rot_out_u16 = to_u16(rot_out, "rot_out")?;
        let n_words = n_rows.div_ceil(32);
        let k_words = k_cols.div_ceil(32);

        let mut codes = Vec::with_capacity(num_experts);
        let mut units = Vec::with_capacity(num_experts);
        let mut sign_names: Vec<Option<&str>> = Vec::with_capacity(num_experts);
        for k in &keys {
            let rec = self
                .file
                .header()
                .tensors
                .get(k)
                .ok_or_else(|| ModelError::MissingWeight(k.clone()))?;
            if rec.shape != [n_rows, k_cols] {
                return Err(ModelError::InvalidShape(format!(
                    "FITQ expert '{k}' shape {:?} != expected [{n_rows}, {k_cols}]",
                    rec.shape
                )));
            }
            let FitqTensorKind::Packed {
                code,
                unit,
                rot_in: e_rin,
                rot_out: e_rout,
                ref sign_in,
                ..
            } = rec.kind
            else {
                return Err(ModelError::UnsupportedFormat(format!(
                    "FITQ expert '{k}' mixes non-packed kind inside packed expert group"
                )));
            };
            if e_rin != rot_in || e_rout != rot_out {
                return Err(ModelError::UnsupportedFormat(format!(
                    "FITQ expert '{k}' rotation ({e_rin}, {e_rout}) != group ({rot_in}, {rot_out})"
                )));
            }
            codes.push(code);
            units.push(unit);
            sign_names.push(sign_in.as_deref());
        }

        let total_scales = num_experts
            .checked_mul(n_rows)
            .ok_or_else(|| ModelError::InvalidShape("FITQ expert rscale count overflow".into()))?;
        let mut rscale_all = Vec::with_capacity(total_scales);
        for (k, &unit) in keys.iter().zip(&units) {
            let s_row = self.file.part_bytes(k, "s_row")?;
            let decoded = decode_f16_scales(s_row, n_rows, unit, k)?;
            rscale_all.extend_from_slice(&decoded);
        }
        let rscale = self
            .backend
            .tensor_from_f32(&rscale_all, &TensorShape::new(vec![num_experts, n_rows]))?;

        let (isign, shared_isign, isign_digest) = if rot_in == 1 {
            (None, true, [0u8; 32])
        } else {
            let first_sn = sign_names[0];
            let all_same = first_sn.is_some() && sign_names.iter().all(|&sn| sn == first_sn);
            if all_same {
                let (sig, digest) =
                    self.load_optional_sign_in(first_sn, rot_in, k_cols, &keys[0])?;
                (sig, true, digest)
            } else {
                let is_cap = num_experts
                    .checked_mul(k_words)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| ModelError::InvalidShape("FITQ expert isign overflow".into()))?;
                let mut all_is = Vec::with_capacity(is_cap);
                for (k, sn_opt) in keys.iter().zip(&sign_names) {
                    let sn = sn_opt.ok_or_else(|| {
                        ModelError::InvalidShape(format!(
                            "FITQ expert '{k}' missing sign_in for rot_in={rot_in}"
                        ))
                    })?;
                    let bits = self.file.part_bytes(sn, "bits")?;
                    if bits.len() != k_words * 4 {
                        return Err(ModelError::InvalidShape(format!(
                            "FITQ sign '{sn}' bytes {} != expected {}",
                            bits.len(),
                            k_words * 4
                        )));
                    }
                    all_is.extend_from_slice(bits);
                }
                let digest = hash_sign_bytes_blake3(&all_is);
                let sig = self.backend.tensor_from_raw_bytes(
                    &all_is,
                    &TensorShape::new(vec![num_experts, k_words]),
                    RawDType::U32,
                )?;
                (Some(sig), false, digest)
            }
        };

        let osign = if rot_out == 1 {
            None
        } else {
            let os_cap = num_experts
                .checked_mul(n_words)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| ModelError::InvalidShape("FITQ expert osign overflow".into()))?;
            let mut all_os = Vec::with_capacity(os_cap);
            for k in &keys {
                let os = self.file.part_bytes(k, "out_signs")?;
                if os.len() != n_words * 4 {
                    return Err(ModelError::InvalidShape(format!(
                        "FITQ expert '{k}' out_signs bytes {} != expected {}",
                        os.len(),
                        n_words * 4
                    )));
                }
                all_os.extend_from_slice(os);
            }
            Some(self.backend.tensor_from_raw_bytes(
                &all_os,
                &TensorShape::new(vec![num_experts, n_words]),
                RawDType::U32,
            )?)
        };

        let first_code = codes[0];
        let homogeneous = codes.iter().all(|&c| c == first_code);
        let tiles_per_exp = (n_rows / 16)
            .checked_mul(k_cols / 16)
            .ok_or_else(|| ModelError::InvalidShape("FITQ expert tile count overflow".into()))?;

        if homogeneous {
            let exp_words = tiles_per_exp
                .checked_mul(first_code.tile_words())
                .ok_or_else(|| ModelError::InvalidShape("FITQ expert words overflow".into()))?;
            let total_bytes = num_experts
                .checked_mul(exp_words)
                .and_then(|w| w.checked_mul(4))
                .ok_or_else(|| ModelError::InvalidShape("FITQ expert slab overflow".into()))?;
            let mut slab = vec![0u8; total_bytes];
            let exp_bytes = exp_words * 4;
            for (e, k) in keys.iter().enumerate() {
                let streams = self.file.part_bytes(k, "streams")?;
                repack_streams_into_le_bytes(
                    streams,
                    n_rows,
                    k_cols,
                    first_code,
                    &mut slab[e * exp_bytes..(e + 1) * exp_bytes],
                    k,
                )?;
            }
            let words_shape = if (k_cols * first_code.tile_words()).is_multiple_of(256) {
                TensorShape::new(vec![
                    num_experts,
                    n_rows,
                    (k_cols * first_code.tile_words()) / 256,
                ])
            } else {
                TensorShape::new(vec![num_experts, exp_words])
            };
            let words = self
                .backend
                .tensor_from_raw_bytes(&slab, &words_shape, RawDType::U32)?;
            drop(slab);
            let sw = TrellisSwitchLinear {
                code: first_code,
                num_experts,
                out_features: n_rows,
                in_features: k_cols,
                rot_in: rot_in_u16,
                rot_out: rot_out_u16,
                words,
                rscale,
                isign,
                osign,
                shared_isign,
                isign_digest,
            };
            let mut ev = self.backend.eval_batch();
            sw.push_eval(&mut ev);
            ev.eval()?;
            return Ok(SwitchLinearWeights::Trellis(Box::new(sw)));
        }

        // Heterogeneous FITQ §8.2 expert group (`t2..t6` mixed in one layer).
        let mut word_offsets = Vec::with_capacity(num_experts + 1);
        let mut offsets_i64 = Vec::with_capacity(num_experts + 1);
        let mut codes_u8 = Vec::with_capacity(num_experts);
        let mut running_words = 0usize;
        word_offsets.push(0u64);
        offsets_i64.push(0i64);
        for &c in &codes {
            let cid = u8::try_from(c.code_id())
                .map_err(|_| ModelError::InvalidShape("FITQ code_id overflows u8".into()))?;
            codes_u8.push(cid);
            let exp_words = tiles_per_exp.checked_mul(c.tile_words()).ok_or_else(|| {
                ModelError::InvalidShape("FITQ mixed expert words overflow".into())
            })?;
            running_words = running_words.checked_add(exp_words).ok_or_else(|| {
                ModelError::InvalidShape("FITQ mixed total words overflow".into())
            })?;
            let word_offset_u64 = u64::try_from(running_words)
                .map_err(|_| ModelError::InvalidShape("FITQ word offset overflows u64".into()))?;
            let gpu_offset_i64 = i64::try_from(running_words)
                .map_err(|_| ModelError::InvalidShape("FITQ word offset overflows i64".into()))?;
            word_offsets.push(word_offset_u64);
            offsets_i64.push(gpu_offset_i64);
        }
        let total_bytes = running_words
            .checked_mul(4)
            .ok_or_else(|| ModelError::InvalidShape("FITQ mixed slab bytes overflow".into()))?;
        let mut slab = vec![0u8; total_bytes];
        for (e, (k, &c)) in keys.iter().zip(&codes).enumerate() {
            let start_w = usize::try_from(word_offsets[e])
                .map_err(|_| ModelError::InvalidShape("FITQ offset overflows usize".into()))?;
            let end_w = usize::try_from(word_offsets[e + 1])
                .map_err(|_| ModelError::InvalidShape("FITQ offset overflows usize".into()))?;
            let streams = self.file.part_bytes(k, "streams")?;
            repack_streams_into_le_bytes(
                streams,
                n_rows,
                k_cols,
                c,
                &mut slab[start_w * 4..end_w * 4],
                k,
            )?;
        }
        let words = self.backend.tensor_from_raw_bytes(
            &slab,
            &TensorShape::new(vec![running_words]),
            RawDType::U32,
        )?;
        drop(slab);
        let expert_codes_gpu = self.backend.tensor_from_raw_bytes(
            &codes_u8,
            &TensorShape::new(vec![num_experts]),
            RawDType::U8,
        )?;
        let word_offsets_gpu = self
            .backend
            .tensor_from_i64(&offsets_i64, &TensorShape::new(vec![num_experts + 1]))?;
        let mixed = TrellisMixedSwitchLinear {
            num_experts,
            out_features: n_rows,
            in_features: k_cols,
            rot_in: rot_in_u16,
            rot_out: rot_out_u16,
            expert_codes: codes,
            word_offsets,
            expert_codes_gpu,
            word_offsets_gpu,
            words,
            rscale,
            isign,
            osign,
            shared_isign,
        };
        let mut ev = self.backend.eval_batch();
        mixed.push_eval(&mut ev);
        ev.eval()?;
        Ok(SwitchLinearWeights::TrellisMixed(Box::new(mixed)))
    }
}
