//! FITQ v1.0 integrity, `meta.source_files`, and zero-allocation §11.1 value checks.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde_json::{Map, Value};

use crate::ModelError;
use crate::fitq::code::{
    TRELLIS_STEP_VALUES, TRELLIS_TILE_VALUES, f16_is_finite, f16_is_zero, ring_word_counts,
    row_words,
};
use crate::fitq::container::{FitqSourceFile, FitqTensorKind, FitqTensorRecord, refuse};
use crate::fitq::container_validate::json_exact_u64;
use crate::fitq::json_scan::object_spans_at;
use crate::fitq::rotation::FitqExactDType;
use crate::fitq::sha256::{Sha256, hex_lower};

pub(super) fn check_integrity(
    meta: &Map<String, Value>,
    tensors: &BTreeMap<String, FitqTensorRecord>,
    text_bytes: &[u8],
    top_spans: &HashMap<String, (usize, usize)>,
    payload: &[u8],
    verify_hashes: bool,
) -> Result<(String, String), ModelError> {
    for forbidden in ["sizes", "stats"] {
        if meta.contains_key(forbidden) {
            return Err(refuse(
                &format!("meta.{forbidden}"),
                "forbidden in FITQ header (§4.2.1)",
            ));
        }
    }
    let ts_obj = meta
        .get("tensor_sha256")
        .and_then(Value::as_object)
        .ok_or_else(|| refuse("meta.tensor_sha256", "missing or not an object"))?;
    if ts_obj.len() != tensors.len() || !tensors.keys().all(|k| ts_obj.contains_key(k)) {
        return Err(refuse(
            "meta.tensor_sha256",
            "keys must match tensors exactly",
        ));
    }
    for (name, val) in ts_obj {
        if !val.as_str().is_some_and(|s| is_lower_hex64(s.as_bytes())) {
            return Err(refuse(
                &format!("meta.tensor_sha256[{name:?}]"),
                "must be 64 lowercase hex digits (§11.1)",
            ));
        }
    }

    let meta_span = top_spans
        .get("meta")
        .ok_or_else(|| refuse("meta", "missing meta byte span"))?;
    let tensors_span = top_spans
        .get("tensors")
        .ok_or_else(|| refuse("tensors", "missing tensors byte span"))?;
    let msp = object_spans_at(text_bytes, meta_span.0)?;
    let ts_span = msp
        .get("tensor_sha256")
        .ok_or_else(|| refuse("meta.tensor_sha256", "missing byte span"))?;
    let sig_span = msp
        .get("signature")
        .ok_or_else(|| refuse("meta.signature", "missing byte span"))?;

    let sig_raw = text_bytes
        .get(sig_span.0..sig_span.1)
        .ok_or_else(|| refuse("meta.signature", "span out of bounds"))?;
    if sig_raw.len() != 66
        || sig_raw[0] != b'"'
        || sig_raw[65] != b'"'
        || !is_lower_hex64(&sig_raw[1..65])
    {
        return Err(refuse("meta.signature", "must be 64 lowercase hex digits"));
    }
    let expected_sig = meta
        .get("signature")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("meta.signature", "not a string"))?;
    let mut sig_hasher = Sha256::new();
    sig_hasher.update(&text_bytes[..=sig_span.0]);
    sig_hasher.update(&[b'0'; 64]);
    sig_hasher.update(&text_bytes[sig_span.1 - 1..]);
    let computed_sig = hex_lower(&sig_hasher.finalize());
    if expected_sig != computed_sig {
        return Err(refuse(
            "meta.signature",
            &format!("{expected_sig} != {computed_sig}"),
        ));
    }

    let expected_wsha = meta
        .get("weights_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("meta.weights_sha256", "missing or not a string"))?;
    let mut w_hasher = Sha256::new();
    w_hasher.update(b"{\"tensor_sha256\":");
    w_hasher.update(&text_bytes[ts_span.0..ts_span.1]);
    w_hasher.update(b",\"tensors\":");
    w_hasher.update(&text_bytes[tensors_span.0..tensors_span.1]);
    w_hasher.update(b"}");
    let computed_wsha = hex_lower(&w_hasher.finalize());
    if expected_wsha != computed_wsha {
        return Err(refuse(
            "meta.weights_sha256",
            &format!("{expected_wsha} != {computed_wsha}"),
        ));
    }

    if verify_hashes {
        for (name, rec) in tensors {
            let expected_hex = ts_obj
                .get(name)
                .and_then(Value::as_str)
                .ok_or_else(|| refuse(&format!("meta.tensor_sha256[{name:?}]"), "not a string"))?;
            let mut hasher = Sha256::new();
            for span in rec.parts.values() {
                hasher.update(&payload[span.offset..span.offset + span.nbytes]);
            }
            let got = hex_lower(&hasher.finalize());
            if expected_hex != got {
                return Err(refuse(
                    &format!("meta.tensor_sha256[{name:?}]"),
                    &format!("{expected_hex} != {got}"),
                ));
            }
        }
    }

    Ok((computed_sig, computed_wsha))
}

pub(super) fn check_source_files(
    meta: &Map<String, Value>,
    folder: &Path,
) -> Result<BTreeMap<String, FitqSourceFile>, ModelError> {
    let mut out = BTreeMap::new();
    let Some(sf_val) = meta.get("source_files") else {
        return Ok(out);
    };
    let sf_obj = sf_val
        .as_object()
        .ok_or_else(|| refuse("meta.source_files", "not an object"))?;
    for (fname, ent_val) in sf_obj {
        let f = format!("meta.source_files[{fname:?}]");
        if fname.is_empty()
            || fname == "."
            || fname == ".."
            || fname.as_bytes().ends_with(b".fitq")
            || !fname
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        {
            return Err(refuse(&f, "invalid plain non-.fitq filename"));
        }
        let ent = ent_val
            .as_object()
            .filter(|o| o.len() == 2)
            .ok_or_else(|| refuse(&f, "expected {bytes, sha256}"))?;
        let bytes =
            json_exact_u64(ent.get("bytes")).ok_or_else(|| refuse(&f, "bytes not integer >= 0"))?;
        let sha = ent
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|s| is_lower_hex64(s.as_bytes()))
            .ok_or_else(|| refuse(&f, "sha256 not 64 lowercase hex"))?;
        let path = folder.join(fname);
        let file_meta = fs::metadata(&path).map_err(|_| refuse(&f, "file missing in folder"))?;
        if !file_meta.is_file() || file_meta.len() != bytes {
            return Err(refuse(&f, "file missing or byte size mismatch"));
        }
        let got_sha = sha256_file(&path)?;
        if got_sha != sha {
            return Err(refuse(&f, "sha256 mismatch"));
        }
        out.insert(
            fname.clone(),
            FitqSourceFile {
                bytes,
                sha256: sha.to_owned(),
            },
        );
    }
    Ok(out)
}

pub(super) fn check_values(
    tensors: &BTreeMap<String, FitqTensorRecord>,
    payload: &[u8],
) -> Result<(), ModelError> {
    for (name, rec) in tensors {
        for pn in ["s_row", "scale"] {
            if let Some(span) = rec.parts.get(pn) {
                let raw = &payload[span.offset..span.offset + span.nbytes];
                for &c in raw.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(c);
                    if !f16_is_finite(bits) {
                        return Err(refuse(
                            &format!("tensors[{name:?}].parts[{pn:?}]"),
                            "row scale not finite",
                        ));
                    }
                    if f16_is_zero(bits) {
                        return Err(refuse(
                            &format!("tensors[{name:?}].parts[{pn:?}]"),
                            "row scale is zero",
                        ));
                    }
                }
            }
        }
        for pn in ["out_signs", "bits"] {
            if let Some(span) = rec.parts.get(pn) {
                let n = rec.shape[0];
                let rem = n % 32;
                if rem != 0 && span.nbytes >= 4 {
                    let tail = &payload[span.offset + span.nbytes - 4..span.offset + span.nbytes];
                    let last = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
                    if (last >> rem) != 0 {
                        return Err(refuse(
                            &format!("tensors[{name:?}].parts[{pn:?}]"),
                            "non-zero unused high sign bits",
                        ));
                    }
                }
            }
        }
        if let FitqTensorKind::PackedRow { code, .. } = rec.kind {
            let (rows, cols) = (rec.shape[0], rec.shape[1]);
            let rem = cols % TRELLIS_TILE_VALUES;
            if rem > 0 {
                let (_, w_c, _) = ring_word_counts(rem, code)?;
                let b_c = (rem / TRELLIS_STEP_VALUES) * code.coarse_step_bits();
                let pad = 32 * w_c - b_c;
                if pad > 0 {
                    let mask = (1u32 << pad) - 1;
                    let rw = row_words(cols, code)?;
                    let pad_word_in_row =
                        (cols / TRELLIS_TILE_VALUES) * code.tile_words() + (w_c - 1);
                    let span = rec
                        .parts
                        .get("streams")
                        .ok_or_else(|| refuse("packedrow", "missing streams"))?;
                    let base = &payload[span.offset..span.offset + span.nbytes];
                    for r in 0..rows {
                        let byte_off = (r * rw + pad_word_in_row) * 4;
                        let word = u32::from_le_bytes([
                            base[byte_off],
                            base[byte_off + 1],
                            base[byte_off + 2],
                            base[byte_off + 3],
                        ]);
                        if (word & mask) != 0 {
                            return Err(refuse(
                                &format!("tensors[{name:?}].parts[\"streams\"]"),
                                "non-zero pad bits in packedrow tail piece",
                            ));
                        }
                    }
                }
            }
        }
        if let FitqTensorKind::Exact {
            dtype: FitqExactDType::Bool,
        } = rec.kind
            && let Some(span) = rec.parts.get("data")
            && payload[span.offset..span.offset + span.nbytes]
                .iter()
                .any(|&b| b > 1)
        {
            return Err(refuse(
                &format!("tensors[{name:?}].parts[\"data\"]"),
                "BOOL byte other than 0 or 1",
            ));
        }
    }
    Ok(())
}

fn is_lower_hex64(bytes: &[u8]) -> bool {
    bytes.len() == 64 && bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn sha256_file(path: &Path) -> Result<String, ModelError> {
    let mut file = File::open(path).map_err(|source| ModelError::ConfigIo {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|source| ModelError::ConfigIo {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}
