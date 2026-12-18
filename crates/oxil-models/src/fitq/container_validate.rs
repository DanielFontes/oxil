//! FITQ v1.0 header record, layout, integrity, source-file, and value validation (§3-§5, §11.1).

use std::collections::{BTreeMap, HashSet};

use serde_json::{Map, Value};

use crate::ModelError;
use crate::fitq::code::{TrellisCode, row_words};
use crate::fitq::container::{FitqPartSpan, FitqTensorKind, FitqTensorRecord, refuse};
use crate::fitq::rotation::FitqExactDType;

pub(super) fn align64(x: usize) -> Result<usize, ModelError> {
    x.checked_add(63)
        .map(|v| v & !63)
        .ok_or_else(|| refuse("layout", "64-byte alignment overflow"))
}

pub(super) fn json_exact_u64(v: Option<&Value>) -> Option<u64> {
    let n = v?.as_number()?;
    if n.is_f64() {
        return None;
    }
    n.as_u64()
}

pub(super) fn json_exact_i64(v: Option<&Value>) -> Option<i64> {
    let n = v?.as_number()?;
    if n.is_f64() {
        return None;
    }
    n.as_i64()
}

pub(super) fn json_exact_usize(v: Option<&Value>) -> Option<usize> {
    usize::try_from(json_exact_u64(v)?).ok()
}

pub(super) fn json_exact_real(v: Option<&Value>) -> Option<f64> {
    let n = v?.as_number()?;
    if !n.is_f64() {
        return None;
    }
    n.as_f64()
}

pub(super) fn parse_record(
    name: &str,
    val: &Value,
    all_tensors: &Map<String, Value>,
) -> Result<FitqTensorRecord, ModelError> {
    let f = format!("tensors[{name:?}]");
    let rec = val
        .as_object()
        .ok_or_else(|| refuse(&f, "record is not an object"))?;
    let kind_str = rec
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(&format!("{f}.kind"), "missing or not a string"))?;
    let layer = json_exact_i64(rec.get("layer"))
        .ok_or_else(|| refuse(&format!("{f}.layer"), "missing or not an integer"))?;
    let role = rec
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(&format!("{f}.role"), "missing or not a string"))?
        .to_owned();
    let shape = parse_shape(rec.get("shape"), &f)?;
    let parts = parse_parts(rec.get("parts"), &f)?;

    validate_record_key_set(rec, kind_str, &f)?;

    let kind = match kind_str {
        "packed" => {
            let (rows, cols) = validate_matrix_shape(&shape, &f)?;
            let (rot_in, rot_out, sign_in) = parse_matrix_rot(rec, rows, cols, all_tensors, &f)?;
            let (code, effort, unit) = parse_code_fields(rec, &f)?;
            FitqTensorKind::Packed {
                code,
                effort,
                unit,
                rot_in,
                rot_out,
                sign_in,
            }
        }
        "plain8" => {
            let (rows, cols) = validate_matrix_shape(&shape, &f)?;
            let (rot_in, rot_out, sign_in) = parse_matrix_rot(rec, rows, cols, all_tensors, &f)?;
            FitqTensorKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
            }
        }
        "int8row" => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                return Err(refuse(
                    &format!("{f}.shape"),
                    "int8row requires [R, d] with R, d >= 1",
                ));
            }
            FitqTensorKind::Int8Row
        }
        "packedrow" => {
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || !shape[1].is_multiple_of(32) {
                return Err(refuse(
                    &format!("{f}.shape"),
                    "packedrow requires [R, d] with R >= 1, d >= 32, d % 32 == 0 (§5.6)",
                ));
            }
            let (code, effort, unit) = parse_code_fields(rec, &f)?;
            FitqTensorKind::PackedRow { code, effort, unit }
        }
        "exact" => {
            let elems = checked_shape_product(&shape)
                .ok_or_else(|| refuse(&format!("{f}.shape"), "shape product overflow"))?;
            if elems == 0 {
                return Err(refuse(&format!("{f}.shape"), "exact tensor has 0 elements"));
            }
            let dt_str = rec
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| refuse(&format!("{f}.dtype"), "not a string"))?;
            let dtype = FitqExactDType::from_str_name(dt_str).ok_or_else(|| {
                refuse(&format!("{f}.dtype"), &format!("unknown dtype {dt_str:?}"))
            })?;
            FitqTensorKind::Exact { dtype }
        }
        "signs" => {
            let n = json_exact_usize(rec.get("n"))
                .ok_or_else(|| refuse(&format!("{f}.n"), "not an integer >= 0"))?;
            let block = json_exact_usize(rec.get("block"))
                .ok_or_else(|| refuse(&format!("{f}.block"), "not an integer >= 0"))?;
            if shape.len() != 1 || shape[0] != n || n == 0 {
                return Err(refuse(
                    &format!("{f}.n"),
                    "n must equal shape[0] and be >= 1",
                ));
            }
            if block == 0 || !block.is_power_of_two() || !n.is_multiple_of(block) {
                return Err(refuse(
                    &format!("{f}.block"),
                    &format!("block={block} must be a power of two dividing n={n}"),
                ));
            }
            FitqTensorKind::Signs { n, block }
        }
        other => {
            return Err(refuse(
                &format!("{f}.kind"),
                &format!("unknown kind {other:?}"),
            ));
        }
    };

    let want_parts = expected_part_sizes(&kind, &shape)?;
    for (pn, want_nb) in &want_parts {
        let Some(span) = parts.get(*pn) else {
            return Err(refuse(
                &format!("{f}.parts"),
                &format!("missing part {pn:?}"),
            ));
        };
        if span.nbytes != *want_nb {
            return Err(refuse(
                &format!("{f}.parts[{pn:?}]"),
                &format!("nbytes {} != expected {want_nb}", span.nbytes),
            ));
        }
    }
    if parts.len() != want_parts.len() {
        let extra = parts
            .keys()
            .find(|k| !want_parts.iter().any(|(pn, _)| *pn == k.as_str()))
            .map_or("unknown", String::as_str);
        return Err(refuse(
            &format!("{f}.parts[{extra:?}]"),
            &format!("part not defined for kind {kind_str:?}"),
        ));
    }

    Ok(FitqTensorRecord {
        layer,
        role,
        shape,
        parts,
        kind,
    })
}

fn validate_record_key_set(
    rec: &Map<String, Value>,
    kind_str: &str,
    field: &str,
) -> Result<(), ModelError> {
    let extra: &[&str] = match kind_str {
        "packed" => &[
            "code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in",
        ],
        "plain8" => &["rot_in", "rot_out", "sign_in"],
        "int8row" => &[],
        "packedrow" => &["code", "effort", "unit", "centre", "L", "kS", "V"],
        "exact" => &["dtype"],
        "signs" => &["n", "block"],
        other => {
            return Err(refuse(
                &format!("{field}.kind"),
                &format!("unknown kind {other:?}"),
            ));
        }
    };
    let mut want: HashSet<&str> = ["kind", "layer", "role", "shape", "parts"]
        .into_iter()
        .collect();
    want.extend(extra.iter().copied());
    let have: HashSet<&str> = rec.keys().map(String::as_str).collect();
    if let Some(missing) = want.iter().find(|k| !have.contains(**k)) {
        return Err(refuse(
            field,
            &format!("missing key {missing:?} for kind {kind_str:?}"),
        ));
    }
    if let Some(extra_key) = have.iter().find(|k| !want.contains(**k)) {
        return Err(refuse(
            &format!("{field}.{extra_key}"),
            &format!("unexpected key for kind {kind_str:?}"),
        ));
    }
    Ok(())
}

fn parse_shape(val: Option<&Value>, field: &str) -> Result<Vec<usize>, ModelError> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| refuse(&format!("{field}.shape"), "not an array"))?;
    let mut shape = Vec::with_capacity(arr.len());
    for item in arr {
        let d = json_exact_usize(Some(item))
            .ok_or_else(|| refuse(&format!("{field}.shape"), "dimension not integer >= 0"))?;
        shape.push(d);
    }
    Ok(shape)
}

fn parse_parts(
    val: Option<&Value>,
    field: &str,
) -> Result<BTreeMap<String, FitqPartSpan>, ModelError> {
    let obj = val
        .and_then(Value::as_object)
        .ok_or_else(|| refuse(&format!("{field}.parts"), "not an object"))?;
    let mut out = BTreeMap::new();
    for (pn, pv) in obj {
        let arr = pv.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
            refuse(
                &format!("{field}.parts[{pn:?}]"),
                "expected [offset, nbytes]",
            )
        })?;
        let offset = json_exact_usize(arr.first())
            .ok_or_else(|| refuse(&format!("{field}.parts[{pn:?}]"), "offset not integer >= 0"))?;
        let nbytes = json_exact_usize(arr.get(1))
            .ok_or_else(|| refuse(&format!("{field}.parts[{pn:?}]"), "nbytes not integer >= 0"))?;
        out.insert(pn.clone(), FitqPartSpan { offset, nbytes });
    }
    Ok(out)
}

fn validate_matrix_shape(shape: &[usize], field: &str) -> Result<(usize, usize), ModelError> {
    if shape.len() != 2
        || shape[0] < 16
        || shape[1] < 16
        || !shape[0].is_multiple_of(16)
        || !shape[1].is_multiple_of(16)
    {
        return Err(refuse(
            &format!("{field}.shape"),
            "matrix shape must be [N, K] positive multiples of 16",
        ));
    }
    Ok((shape[0], shape[1]))
}

fn parse_matrix_rot(
    rec: &Map<String, Value>,
    rows: usize,
    cols: usize,
    all_tensors: &Map<String, Value>,
    field: &str,
) -> Result<(usize, usize, Option<String>), ModelError> {
    let rot_in = json_exact_usize(rec.get("rot_in"))
        .ok_or_else(|| refuse(&format!("{field}.rot_in"), "not an integer"))?;
    let rot_out = json_exact_usize(rec.get("rot_out"))
        .ok_or_else(|| refuse(&format!("{field}.rot_out"), "not an integer"))?;
    if rot_in == 0 || !rot_in.is_power_of_two() || !cols.is_multiple_of(rot_in) {
        return Err(refuse(
            &format!("{field}.rot_in"),
            "not a power of two dividing K",
        ));
    }
    if rot_out == 0 || !rot_out.is_power_of_two() || !rows.is_multiple_of(rot_out) {
        return Err(refuse(
            &format!("{field}.rot_out"),
            "not a power of two dividing N",
        ));
    }
    let sign_in = match rec.get("sign_in") {
        Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        _ => {
            return Err(refuse(
                &format!("{field}.sign_in"),
                "must be string or null",
            ));
        }
    };
    if sign_in.is_none() != (rot_in == 1) {
        return Err(refuse(
            &format!("{field}.sign_in"),
            "sign_in must be null iff rot_in == 1",
        ));
    }
    if let Some(ref sn) = sign_in {
        let target = all_tensors
            .get(sn)
            .and_then(Value::as_object)
            .ok_or_else(|| refuse(&format!("{field}.sign_in"), &format!("{sn:?} missing")))?;
        if target.get("kind").and_then(Value::as_str) != Some("signs") {
            return Err(refuse(
                &format!("{field}.sign_in"),
                "target is not kind 'signs'",
            ));
        }
        if json_exact_usize(target.get("n")) != Some(cols)
            || json_exact_usize(target.get("block")) != Some(rot_in)
        {
            return Err(refuse(
                &format!("{field}.sign_in"),
                "target signs (n, block) does not match (K, rot_in)",
            ));
        }
    }
    Ok((rot_in, rot_out, sign_in))
}

#[allow(clippy::cast_possible_truncation)]
fn parse_code_fields(
    rec: &Map<String, Value>,
    field: &str,
) -> Result<(TrellisCode, String, f32), ModelError> {
    let code_str = rec
        .get("code")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(&format!("{field}.code"), "not a string"))?;
    let code = TrellisCode::from_str_name(code_str).ok_or_else(|| {
        refuse(
            &format!("{field}.code"),
            &format!("unknown code {code_str:?}"),
        )
    })?;
    let effort = rec
        .get("effort")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse(&format!("{field}.effort"), "not a string"))?
        .to_owned();
    if json_exact_usize(rec.get("L")) != Some(code.window_bits()) {
        return Err(refuse(
            &format!("{field}.L"),
            "L does not match code constant",
        ));
    }
    if json_exact_usize(rec.get("kS")) != Some(code.step_bits()) {
        return Err(refuse(
            &format!("{field}.kS"),
            "kS does not match code constant",
        ));
    }
    if json_exact_usize(rec.get("V")) != Some(4) {
        return Err(refuse(&format!("{field}.V"), "V must equal 4"));
    }
    let centre = json_exact_real(rec.get("centre"))
        .ok_or_else(|| refuse(&format!("{field}.centre"), "must be a JSON real"))?;
    if (centre - f64::from(code.centre())).abs() != 0.0 {
        return Err(refuse(
            &format!("{field}.centre"),
            "centre does not match code constant",
        ));
    }
    let unit_f64 = json_exact_real(rec.get("unit"))
        .ok_or_else(|| refuse(&format!("{field}.unit"), "must be a JSON real"))?;
    if !unit_f64.is_finite() || unit_f64 <= 0.0 {
        return Err(refuse(
            &format!("{field}.unit"),
            "must be finite and positive",
        ));
    }
    let unit = unit_f64 as f32;
    if (f64::from(unit) - unit_f64).abs() != 0.0 {
        return Err(refuse(
            &format!("{field}.unit"),
            "unit is not an exact fp32 value (§6.7)",
        ));
    }
    Ok((code, effort, unit))
}

fn checked_mul(a: usize, b: usize, ctx: &str) -> Result<usize, ModelError> {
    a.checked_mul(b)
        .ok_or_else(|| refuse(ctx, "byte size overflow"))
}

pub(super) fn expected_part_sizes(
    kind: &FitqTensorKind,
    shape: &[usize],
) -> Result<Vec<(&'static str, usize)>, ModelError> {
    let mut out = Vec::new();
    match kind {
        FitqTensorKind::Packed { code, rot_out, .. } => {
            let (rows, cols) = (shape[0], shape[1]);
            out.push(("s_row", checked_mul(2, rows, "parts.s_row")?));
            let tiles = checked_mul(rows / 16, cols / 16, "parts.streams")?;
            let words = checked_mul(tiles, code.tile_words(), "parts.streams")?;
            out.push(("streams", checked_mul(words, 4, "parts.streams")?));
            if *rot_out > 1 {
                out.push((
                    "out_signs",
                    checked_mul(4, rows.div_ceil(32), "parts.out_signs")?,
                ));
            }
        }
        FitqTensorKind::Plain8 { rot_out, .. } => {
            let (rows, cols) = (shape[0], shape[1]);
            out.push(("s_row", checked_mul(2, rows, "parts.s_row")?));
            out.push(("u8", checked_mul(rows, cols, "parts.u8")?));
            if *rot_out > 1 {
                out.push((
                    "out_signs",
                    checked_mul(4, rows.div_ceil(32), "parts.out_signs")?,
                ));
            }
        }
        FitqTensorKind::Int8Row => {
            out.push(("scale", checked_mul(2, shape[0], "parts.scale")?));
            out.push(("u8", checked_mul(shape[0], shape[1], "parts.u8")?));
        }
        FitqTensorKind::PackedRow { code, .. } => {
            let rw = row_words(shape[1], *code)?;
            out.push(("scale", checked_mul(2, shape[0], "parts.scale")?));
            let words = checked_mul(shape[0], rw, "parts.streams")?;
            out.push(("streams", checked_mul(4, words, "parts.streams")?));
        }
        FitqTensorKind::Exact { dtype } => {
            let elems = checked_shape_product(shape)
                .ok_or_else(|| refuse("shape", "shape product overflow"))?;
            out.push(("data", checked_mul(elems, dtype.byte_size(), "parts.data")?));
        }
        FitqTensorKind::Signs { n, .. } => {
            out.push(("bits", checked_mul(4, n.div_ceil(32), "parts.bits")?));
        }
    }
    if out.iter().any(|(_, nb)| *nb == 0) {
        return Err(refuse("parts", "zero-byte part is not permitted (§3.3)"));
    }
    Ok(out)
}

fn checked_shape_product(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

pub(super) fn check_layout(
    tensors: &BTreeMap<String, FitqTensorRecord>,
    payload: &[u8],
) -> Result<(), ModelError> {
    let mut end = 0usize;
    let mut first = true;
    for (name, rec) in tensors {
        for (pn, span) in &rec.parts {
            let want = if first { 0 } else { align64(end)? };
            first = false;
            if span.offset != want {
                return Err(refuse(
                    &format!("tensors[{name:?}].parts[{pn:?}]"),
                    &format!("offset {} != expected {want}", span.offset),
                ));
            }
            let part_end = span
                .offset
                .checked_add(span.nbytes)
                .ok_or_else(|| refuse("parts", "offset + nbytes overflow"))?;
            if part_end > payload.len() {
                return Err(refuse(
                    &format!("tensors[{name:?}].parts[{pn:?}]"),
                    "runs past end of file",
                ));
            }
            if span.offset > end && payload[end..span.offset].iter().any(|&b| b != 0) {
                return Err(refuse(
                    &format!("tensors[{name:?}].parts[{pn:?}]"),
                    "non-zero gap byte before part",
                ));
            }
            end = part_end;
        }
    }
    if payload.len() != end {
        return Err(refuse(
            "file size",
            &format!(
                "{} trailing bytes after last part",
                payload.len().saturating_sub(end)
            ),
        ));
    }
    Ok(())
}
