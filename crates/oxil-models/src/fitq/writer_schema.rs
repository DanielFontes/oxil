//! FITQ v1.0 writer schema validation, §11.1 payload verification, and canonical JSON builder.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::ModelError;
use crate::fitq::code::{
    TRELLIS_TILE_VALUES, check_ring_pad_bits, f16_is_finite, f16_is_zero, row_words,
};
use crate::fitq::container::{FITQ_CONTAINER_VERSION, FitqNames, FitqTensorKind};
use crate::fitq::rotation::FitqExactDType;
use crate::fitq::writer::DeclaredTensor;

pub(super) fn sort_json_value(v: Value) -> Value {
    match v {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .into_iter()
                .map(|(k, val)| (k, sort_json_value(val)))
                .collect();
            Value::Object(sorted.into_iter().collect())
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(sort_json_value).collect()),
        other => other,
    }
}

pub(super) fn validate_declared_schema(
    name: &str,
    shape: &[usize],
    kind: &FitqTensorKind,
) -> Result<(), ModelError> {
    let check_rot = |rot_in: usize,
                     rot_out: usize,
                     rows: usize,
                     cols: usize|
     -> Result<(), ModelError> {
        if rot_in == 0 || !rot_in.is_power_of_two() || rot_in > 4096 || !cols.is_multiple_of(rot_in)
        {
            return Err(ModelError::InvalidShape(format!(
                "{name}: invalid rot_in={rot_in} for cols={cols}"
            )));
        }
        if rot_out == 0
            || !rot_out.is_power_of_two()
            || rot_out > 128
            || !rows.is_multiple_of(rot_out)
        {
            return Err(ModelError::InvalidShape(format!(
                "{name}: invalid rot_out={rot_out} for rows={rows}"
            )));
        }
        Ok(())
    };
    match kind {
        FitqTensorKind::Packed {
            effort,
            unit,
            rot_in,
            rot_out,
            ..
        } => {
            let &[rows, cols] = shape else {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: packed tensor must be 2D, got {shape:?}"
                )));
            };
            if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: packed shape [{rows}, {cols}] must be positive multiples of 16"
                )));
            }
            if effort.is_empty() || !unit.is_finite() || *unit <= 0.0 {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: packed effort must be non-empty and unit finite positive"
                )));
            }
            check_rot(*rot_in, *rot_out, rows, cols)
        }
        FitqTensorKind::Plain8 {
            rot_in, rot_out, ..
        } => {
            let &[rows, cols] = shape else {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: plain8 tensor must be 2D, got {shape:?}"
                )));
            };
            if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: plain8 shape [{rows}, {cols}] must be positive multiples of 16"
                )));
            }
            check_rot(*rot_in, *rot_out, rows, cols)
        }
        FitqTensorKind::Int8Row => {
            let &[rows, cols] = shape else {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: int8row tensor must be 2D, got {shape:?}"
                )));
            };
            if rows == 0 || cols == 0 {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: int8row dims must be positive"
                )));
            }
            Ok(())
        }
        FitqTensorKind::PackedRow { effort, unit, .. } => {
            let &[rows, cols] = shape else {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: packedrow tensor must be 2D, got {shape:?}"
                )));
            };
            if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: packedrow shape [{rows}, {cols}] requires cols % 32 == 0"
                )));
            }
            if effort.is_empty() || !unit.is_finite() || *unit <= 0.0 {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: packedrow effort must be non-empty and unit finite positive"
                )));
            }
            Ok(())
        }
        FitqTensorKind::Exact { .. } => {
            if shape.is_empty() || shape.contains(&0) {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: exact shape {shape:?} must be non-empty with positive dims"
                )));
            }
            Ok(())
        }
        FitqTensorKind::Signs { n, block } => {
            if shape != [*n]
                || *n == 0
                || *block == 0
                || !block.is_power_of_two()
                || !n.is_multiple_of(*block)
            {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: signs shape {shape:?} invalid for n={n}, block={block}"
                )));
            }
            Ok(())
        }
    }
}

pub(super) fn validate_part_values(
    name: &str,
    kind: &FitqTensorKind,
    shape: &[usize],
    parts: &BTreeMap<&str, &[u8]>,
) -> Result<(), ModelError> {
    for pn in ["s_row", "scale"] {
        if let Some(&raw) = parts.get(pn) {
            for &c in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(c);
                if !f16_is_finite(bits) || f16_is_zero(bits) {
                    return Err(ModelError::InvalidShape(format!(
                        "{name}.{pn}: invalid f16 scale 0x{bits:04x} (FITQ §11.1 forbids zero/NaN/Inf)"
                    )));
                }
            }
        }
    }
    for pn in ["out_signs", "bits"] {
        if let Some(&raw) = parts.get(pn) {
            let rem = shape.first().copied().unwrap_or(0) % 32;
            if rem != 0 && raw.len() >= 4 {
                let tail = &raw[raw.len() - 4..];
                let last = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
                if (last >> rem) != 0 {
                    return Err(ModelError::InvalidShape(format!(
                        "{name}.{pn}: non-zero unused high sign bits (§11.1)"
                    )));
                }
            }
        }
    }
    if let FitqTensorKind::PackedRow { code, .. } = kind {
        let rem = shape[1] % TRELLIS_TILE_VALUES;
        if rem > 0
            && let Some(&raw) = parts.get("streams")
        {
            let rw = row_words(shape[1], *code)?;
            let full_w = (shape[1] / TRELLIS_TILE_VALUES) * code.tile_words();
            let tail_w = rw - full_w;
            let mut row_tail = vec![0u32; tail_w];
            for r in 0..shape[0] {
                let byte_off = (r * rw + full_w) * 4;
                for (i, slot) in row_tail.iter_mut().enumerate().take(tail_w) {
                    let b = byte_off + i * 4;
                    *slot = u32::from_le_bytes([raw[b], raw[b + 1], raw[b + 2], raw[b + 3]]);
                }
                if !check_ring_pad_bits(&row_tail, rem, *code)? {
                    return Err(ModelError::InvalidShape(format!(
                        "{name}.streams: non-zero pad bits in packedrow tail (§11.1)"
                    )));
                }
            }
        }
    }
    if let FitqTensorKind::Exact {
        dtype: FitqExactDType::Bool,
    } = kind
        && let Some(&raw) = parts.get("data")
        && raw.iter().any(|&b| b > 1)
    {
        return Err(ModelError::InvalidShape(format!(
            "{name}.data: BOOL byte > 1 (§11.1)"
        )));
    }
    Ok(())
}

pub(super) fn build_tensors_json(tensors: &BTreeMap<String, DeclaredTensor>) -> Map<String, Value> {
    let mut out = Map::new();
    for (name, rec) in tensors {
        let mut parts_obj = Map::new();
        for (pn, sp) in &rec.spans {
            parts_obj.insert(pn.clone(), json!([sp.offset, sp.nbytes]));
        }
        let mut m = Map::new();
        match &rec.kind {
            FitqTensorKind::Packed {
                code,
                effort,
                unit,
                rot_in,
                rot_out,
                sign_in,
            } => {
                m.insert("L".into(), json!(code.window_bits()));
                m.insert("V".into(), json!(4));
                m.insert("centre".into(), json!(f64::from(code.centre())));
                m.insert("code".into(), json!(code.as_str()));
                m.insert("effort".into(), json!(effort));
                m.insert("kS".into(), json!(code.step_bits()));
                m.insert("kind".into(), json!("packed"));
                m.insert("layer".into(), json!(rec.layer));
                m.insert("parts".into(), Value::Object(parts_obj));
                m.insert("role".into(), json!(rec.role));
                m.insert("rot_in".into(), json!(rot_in));
                m.insert("rot_out".into(), json!(rot_out));
                m.insert("shape".into(), json!(rec.shape));
                m.insert("sign_in".into(), json!(sign_in));
                m.insert("unit".into(), json!(f64::from(*unit)));
            }
            FitqTensorKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
            } => {
                m.insert("kind".into(), json!("plain8"));
                m.insert("layer".into(), json!(rec.layer));
                m.insert("parts".into(), Value::Object(parts_obj));
                m.insert("role".into(), json!(rec.role));
                m.insert("rot_in".into(), json!(rot_in));
                m.insert("rot_out".into(), json!(rot_out));
                m.insert("shape".into(), json!(rec.shape));
                m.insert("sign_in".into(), json!(sign_in));
            }
            FitqTensorKind::Int8Row => {
                m.insert("kind".into(), json!("int8row"));
                m.insert("layer".into(), json!(rec.layer));
                m.insert("parts".into(), Value::Object(parts_obj));
                m.insert("role".into(), json!(rec.role));
                m.insert("shape".into(), json!(rec.shape));
            }
            FitqTensorKind::PackedRow { code, effort, unit } => {
                m.insert("L".into(), json!(code.window_bits()));
                m.insert("V".into(), json!(4));
                m.insert("centre".into(), json!(f64::from(code.centre())));
                m.insert("code".into(), json!(code.as_str()));
                m.insert("effort".into(), json!(effort));
                m.insert("kS".into(), json!(code.step_bits()));
                m.insert("kind".into(), json!("packedrow"));
                m.insert("layer".into(), json!(rec.layer));
                m.insert("parts".into(), Value::Object(parts_obj));
                m.insert("role".into(), json!(rec.role));
                m.insert("shape".into(), json!(rec.shape));
                m.insert("unit".into(), json!(f64::from(*unit)));
            }
            FitqTensorKind::Exact { dtype } => {
                m.insert("dtype".into(), json!(dtype.as_str()));
                m.insert("kind".into(), json!("exact"));
                m.insert("layer".into(), json!(rec.layer));
                m.insert("parts".into(), Value::Object(parts_obj));
                m.insert("role".into(), json!(rec.role));
                m.insert("shape".into(), json!(rec.shape));
            }
            FitqTensorKind::Signs { n, block } => {
                m.insert("block".into(), json!(block));
                m.insert("kind".into(), json!("signs"));
                m.insert("layer".into(), json!(rec.layer));
                m.insert("n".into(), json!(n));
                m.insert("parts".into(), Value::Object(parts_obj));
                m.insert("role".into(), json!(rec.role));
                m.insert("shape".into(), json!(rec.shape));
            }
        }
        out.insert(name.clone(), Value::Object(m));
    }
    out
}

pub(super) fn build_root_json(
    names: &FitqNames,
    drafter: Option<&Value>,
    source_files: &BTreeMap<String, (u64, String)>,
    tensors: &BTreeMap<String, DeclaredTensor>,
    tensor_sha: &BTreeMap<String, String>,
    weights_sha: &str,
    sig: &str,
) -> Value {
    let mut names_obj = Map::new();
    names_obj.insert("embedding".into(), json!(names.embedding));
    names_obj.insert("experts".into(), json!(names.experts));
    names_obj.insert("head".into(), json!(names.head));
    names_obj.insert("layers".into(), json!(names.layers));

    let mut ts_obj = Map::new();
    for (k, v) in tensor_sha {
        ts_obj.insert(k.clone(), json!(v));
    }

    let mut meta = Map::new();
    if let Some(d) = drafter {
        meta.insert("drafter".into(), d.clone());
    }
    meta.insert("names".into(), Value::Object(names_obj));
    meta.insert("signature".into(), json!(sig));
    meta.insert("snapshot".into(), json!("1.0"));
    if !source_files.is_empty() {
        let mut sf_obj = Map::new();
        for (fname, (bytes, sha)) in source_files {
            let mut ent = Map::new();
            ent.insert("bytes".into(), json!(bytes));
            ent.insert("sha256".into(), json!(sha));
            sf_obj.insert(fname.clone(), Value::Object(ent));
        }
        meta.insert("source_files".into(), Value::Object(sf_obj));
    }
    meta.insert("tensor_sha256".into(), Value::Object(ts_obj));
    meta.insert("weights_sha256".into(), json!(weights_sha));

    let mut root = Map::new();
    root.insert("format".into(), json!("FITQ"));
    root.insert("meta".into(), Value::Object(meta));
    root.insert("tensors".into(), Value::Object(build_tensors_json(tensors)));
    root.insert("version".into(), json!(FITQ_CONTAINER_VERSION));
    Value::Object(root)
}
