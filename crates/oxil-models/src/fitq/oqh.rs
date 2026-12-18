//! `oQh` format v2 `.safetensors` schema parsing, strict `oQh` v1 refusal, and CPU oracle.
//!
//! Follows the open `oQh` format v2 checkpoint convention (`config.json["omlx_oqh"]` with
//! `version == 2` and pre-repacked `tq_words`, `tq_rscale`, `tq_isign`, `tq_osign` tensors).

use std::collections::HashMap;

use serde_json::Value;

use crate::ModelError;
use crate::fitq::code::{TRELLIS_TILE_VALUES, TrellisCode, decode_tile, unrepack_tile_words};
use crate::fitq::rotation::{unpack_signs, unrotate_f64_to_f32};

/// Parsed `config.json["omlx_oqh"]` block for an `oQh` v2 checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OqhConfig {
    /// Format version (always `2`; legacy `version == 1` is refused at parse time).
    pub version: u32,
    /// Per-tensor trellis code overrides keyed by checkpoint parameter prefix.
    pub tensors: HashMap<String, TrellisCode>,
}

impl OqhConfig {
    /// Parses `config.json["omlx_oqh"]` if present, refusing legacy `oQh` v1 cleanly.
    pub fn parse_from_root(root: &Value) -> Result<Option<Self>, ModelError> {
        let Some(oqh_val) = root.get("omlx_oqh") else {
            return Ok(None);
        };
        Self::parse_from_object(oqh_val).map(Some)
    }

    /// Parses an `omlx_oqh` JSON object directly (supports standalone `omlx_oqh.json` files).
    pub fn parse_from_object(oqh_val: &Value) -> Result<Self, ModelError> {
        let obj = oqh_val.as_object().ok_or_else(|| {
            ModelError::UnsupportedFormat("omlx_oqh metadata must be a JSON object".into())
        })?;
        let version_u64 = obj.get("version").and_then(Value::as_u64).ok_or_else(|| {
            ModelError::UnsupportedFormat("omlx_oqh.version missing or invalid".into())
        })?;
        if version_u64 != 2 {
            return Err(ModelError::UnsupportedFormat(format!(
                "oQh format version {version_u64} (legacy rotated affine) is unsupported; \
                 OXIL supports oQh v2 (trellis) and native .fitq containers"
            )));
        }
        let mut tensors = HashMap::new();
        if let Some(tensors_val) = obj.get("tensors") {
            let tmap = tensors_val.as_object().ok_or_else(|| {
                ModelError::UnsupportedFormat("omlx_oqh.tensors must be a JSON object".into())
            })?;
            for (prefix, entry) in tmap {
                let code_str = entry.get("code").and_then(Value::as_str).ok_or_else(|| {
                    ModelError::UnsupportedFormat(format!(
                        "omlx_oqh.tensors[{prefix:?}] missing valid \"code\" string"
                    ))
                })?;
                let code = TrellisCode::from_str_name(code_str).ok_or_else(|| {
                    ModelError::UnsupportedFormat(format!(
                        "omlx_oqh.tensors[{prefix:?}] has unknown FITQ code {code_str:?}"
                    ))
                })?;
                tensors.insert(prefix.clone(), code);
            }
        }
        Ok(Self {
            version: 2,
            tensors,
        })
    }

    /// Resolves the declared trellis code for `prefix`, trying raw and `language_model.` variants.
    #[must_use]
    pub fn resolve(&self, prefix: &str) -> Option<TrellisCode> {
        if let Some(&c) = self.tensors.get(prefix) {
            return Some(c);
        }
        if let Some(stripped) = prefix.strip_prefix("language_model.")
            && let Some(&c) = self.tensors.get(stripped)
        {
            return Some(c);
        }
        let prefixed = format!("language_model.{prefix}");
        self.tensors.get(&prefixed).copied()
    }
}

/// Defense-in-depth gate refusing any legacy `oQh` v1 `.oqh_signs` tensor keys even if
/// `config.json` was hand-edited or absent.
pub fn validate_no_oqh_v1_keys<'a>(
    keys: impl IntoIterator<Item = &'a str>,
) -> Result<(), ModelError> {
    for key in keys {
        if key == "oqh_signs" || key.ends_with(".oqh_signs") {
            return Err(ModelError::UnsupportedFormat(format!(
                "legacy oQh v1 tensor {key:?} detected; OXIL supports oQh v2 (trellis) \
                 and native .fitq containers"
            )));
        }
    }
    Ok(())
}

/// Self-describing dimensions and code deduced from an `oQh` v2 `(tq_words, tq_rscale, tq_isign, tq_osign)` tuple.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OqhTensorSpec {
    /// Deduced (and config-verified) FITQ trellis code.
    pub code: TrellisCode,
    /// Expert count for 3D stacked MoE tensors (`None` for 2D dense projections).
    pub num_experts: Option<usize>,
    /// Output feature dimension `N`.
    pub out_features: usize,
    /// Input feature dimension `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`128..=4096`).
    pub rot_in: u16,
    /// Output Hadamard block size (`128` for `oQh` v2).
    pub rot_out: u16,
    /// `true` for 3D MoE tensors sharing one 2D `tq_isign` across all experts (e.g. `gate_up_proj`).
    pub shared_isign: bool,
}

/// Deduces and validates `(code, E, N, K, rot_in, rot_out, shared_isign)` from `oQh` v2 tensor shapes.
pub fn deduce_oqh_v2_spec(
    prefix: &str,
    words_shape: &[usize],
    rscale_shape: &[usize],
    isign_shape: &[usize],
    osign_shape: &[usize],
    declared_code: Option<TrellisCode>,
) -> Result<OqhTensorSpec, ModelError> {
    let (
        num_experts,
        out_features,
        words_cols,
        shared_isign,
        isign_blocks,
        isign_words,
        osign_blocks,
        osign_words,
    ) = match words_shape {
        [n, wcols] => {
            if rscale_shape != [*n] {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}.tq_rscale shape {rscale_shape:?} != [{n}]"
                )));
            }
            let [ib, iw] = isign_shape else {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}.tq_isign expected 2D shape, got {isign_shape:?}"
                )));
            };
            let [ob, ow] = osign_shape else {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}.tq_osign expected 2D shape, got {osign_shape:?}"
                )));
            };
            (None, *n, *wcols, true, *ib, *iw, *ob, *ow)
        }
        [e, n, wcols] => {
            if *e == 0 {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}.tq_words expert count must be >= 1"
                )));
            }
            if rscale_shape != [*e, *n] {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}.tq_rscale shape {rscale_shape:?} != [{e}, {n}]"
                )));
            }
            let (shared, ib, iw) = match isign_shape {
                [ib, iw] => (true, *ib, *iw),
                [ie, ib, iw] if *ie == *e => (false, *ib, *iw),
                _ => {
                    return Err(ModelError::InvalidShape(format!(
                        "{prefix}.tq_isign shape {isign_shape:?} incompatible with E={e}"
                    )));
                }
            };
            let [oe, ob, ow] = osign_shape else {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}.tq_osign expected 3D [{e}, N/128, 4], got {osign_shape:?}"
                )));
            };
            if *oe != *e {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}.tq_osign expert count {oe} != {e}"
                )));
            }
            (Some(*e), *n, *wcols, shared, ib, iw, *ob, *ow)
        }
        _ => {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}.tq_words expected 2D or 3D shape, got {words_shape:?}"
            )));
        }
    };

    let rot_in_usize = isign_words
        .checked_mul(32)
        .ok_or_else(|| ModelError::InvalidShape(format!("{prefix}: rot_in overflow")))?;
    let in_features = isign_blocks
        .checked_mul(rot_in_usize)
        .ok_or_else(|| ModelError::InvalidShape(format!("{prefix}: in_features overflow")))?;
    let rot_out_usize = osign_words
        .checked_mul(32)
        .ok_or_else(|| ModelError::InvalidShape(format!("{prefix}: rot_out overflow")))?;

    if rot_out_usize != 128 {
        return Err(ModelError::InvalidShape(format!(
            "{prefix}: oQh v2 requires rot_out == 128, got {rot_out_usize}"
        )));
    }
    let osign_covered = osign_blocks.checked_mul(rot_out_usize).ok_or_else(|| {
        ModelError::InvalidShape(format!("{prefix}: osign row coverage overflow"))
    })?;
    if osign_covered != out_features {
        return Err(ModelError::InvalidShape(format!(
            "{prefix}: osign covers {osign_covered} rows != N={out_features}"
        )));
    }
    if in_features == 0
        || out_features == 0
        || !in_features.is_multiple_of(128)
        || !out_features.is_multiple_of(128)
        || !rot_in_usize.is_power_of_two()
        || !(128..=4096).contains(&rot_in_usize)
    {
        return Err(ModelError::InvalidShape(format!(
            "{prefix}: invalid oQh v2 geometry N={out_features}, K={in_features}, rot_in={rot_in_usize}"
        )));
    }

    let numer = words_cols
        .checked_mul(256)
        .ok_or_else(|| ModelError::InvalidShape(format!("{prefix}: words_cols overflow")))?;
    if !numer.is_multiple_of(in_features) {
        return Err(ModelError::InvalidShape(format!(
            "{prefix}: words_cols={words_cols} * 256 not divisible by K={in_features}"
        )));
    }
    let tile_w = numer / in_features;
    let code = TrellisCode::from_tile_words(tile_w).ok_or_else(|| {
        ModelError::UnsupportedFormat(format!(
            "{prefix}: deduced tile word count W={tile_w} matches no FITQ code"
        ))
    })?;
    if let Some(decl) = declared_code
        && decl != code
    {
        return Err(ModelError::InvalidShape(format!(
            "{prefix}: config declares code {} but tq_words shape implies {}",
            decl.as_str(),
            code.as_str()
        )));
    }

    let rot_in = u16::try_from(rot_in_usize)
        .map_err(|_| ModelError::InvalidShape(format!("{prefix}: rot_in overflows u16")))?;
    let rot_out = u16::try_from(rot_out_usize)
        .map_err(|_| ModelError::InvalidShape(format!("{prefix}: rot_out overflows u16")))?;

    Ok(OqhTensorSpec {
        code,
        num_experts,
        out_features,
        in_features,
        rot_in,
        rot_out,
        shared_isign,
    })
}

/// CPU reference dequantizer for a pre-repacked `oQh` v2 dense tensor (`rscale` already includes `unit`).
///
/// Unrepacks the kernel tile-group words back to canonical FITQ tiles, applies `(q - centre) * rscale`,
/// and unrotates in `f64` back to the original weight basis (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn dequantize_oqh_v2_dense_cpu(
    words_repacked: &[u32],
    rscale: &[f32],
    isign_words: &[u32],
    osign_words: &[u32],
    code: TrellisCode,
    rows: usize,
    cols: usize,
    rot_in: usize,
    rot_out: usize,
) -> Result<Vec<f32>, ModelError> {
    if rscale.len() != rows {
        return Err(ModelError::InvalidShape(format!(
            "oQh rscale len {} != rows {rows}",
            rscale.len()
        )));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| ModelError::InvalidShape("oQh dequant element count overflow".into()))?;
    let canonical = unrepack_tile_words(words_repacked, rows, cols, code)?;
    let w = code.tile_words();
    let tile_rows = rows / 16;
    let tile_cols = cols / 16;
    let centre = code.centre();
    let mut rotated = vec![0.0_f32; total];
    let mut tile_q = [0u8; TRELLIS_TILE_VALUES];

    for tr in 0..tile_rows {
        for tc in 0..tile_cols {
            let idx = tr * tile_cols + tc;
            decode_tile(&canonical[idx * w..(idx + 1) * w], code, &mut tile_q)?;
            for lr in 0..16 {
                let r = tr * 16 + lr;
                let rs = rscale[r];
                let dst_off = r * cols + tc * 16;
                for lc in 0..16 {
                    let q = tile_q[lr * 16 + lc];
                    rotated[dst_off + lc] = (f32::from(q) - centre) * rs;
                }
            }
        }
    }
    let sig_in = unpack_signs(isign_words, cols)?;
    let sig_out = unpack_signs(osign_words, rows)?;
    unrotate_f64_to_f32(
        &rotated,
        rows,
        cols,
        Some(&sig_in),
        rot_in,
        Some(&sig_out),
        rot_out,
    )
}
