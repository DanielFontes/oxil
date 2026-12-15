//! Adversarial edge-case regression suite for FITQ v1.0 container hardening, `oQh` v2 dtype
//! validation, integer overflow guards, and trellis output-sign fusion invariants.

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, RawDType, SafetensorsShard, TensorShape};
use oxil_models::fitq::json_scan::validate_no_dup_keys_and_top_spans;
use oxil_models::fitq::sha256::Sha256;
use oxil_models::fitq::{
    FitqFile, OqhConfig, TrellisCode, TrellisLinear, deduce_oqh_v2_spec, hash_u32_slice_blake3,
    repack_tile_words, unrotate_f64_to_f32, validate_no_oqh_v1_keys,
};
use oxil_models::{
    LinearWeights, ModelError, QuantizationMap, WeightStore, fuse_linears_along_rows,
};
use serde_json::{Map, Value, json};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "oxil_fitq_edge_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Builds a structurally signed `.fitq` byte vector from custom `meta` extras, `tensors` JSON,
/// and raw `payload` bytes so individual §11.1 rejection paths can be targeted in isolation.
fn build_signed_fitq(
    mut meta: Map<String, Value>,
    tensors: &Value,
    payload: &[u8],
) -> Result<Vec<u8>, Box<dyn Error>> {
    let ts_json = serde_json::to_string(meta.get("tensor_sha256").ok_or("missing tensor_sha256")?)?;
    let tensors_json = serde_json::to_string(tensors)?;
    let mut wh = Sha256::new();
    wh.update(b"{\"tensor_sha256\":");
    wh.update(ts_json.as_bytes());
    wh.update(b",\"tensors\":");
    wh.update(tensors_json.as_bytes());
    wh.update(b"}");
    if !meta.contains_key("weights_sha256") {
        meta.insert("weights_sha256".into(), Value::String(wh.finalize_hex()));
    }
    meta.insert("signature".into(), Value::String("0".repeat(64)));

    let hdr = json!({
        "format": "FITQ",
        "meta": Value::Object(meta),
        "tensors": tensors,
        "version": 1
    });
    let mut text = serde_json::to_string(&hdr)?;
    let placeholder = format!("\"signature\":\"{}\"", "0".repeat(64));
    let sig_hex = {
        let mut sh = Sha256::new();
        sh.update(text.as_bytes());
        sh.finalize_hex()
    };
    text = text.replacen(&placeholder, &format!("\"signature\":\"{sig_hex}\""), 1);

    let total_hdr = (16 + text.len()).div_ceil(64) * 64;
    let h = total_hdr - 16;
    let mut out = Vec::with_capacity(total_hdr + payload.len());
    out.extend_from_slice(b"FITQ");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(h as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    out.resize(total_hdr, b' ');
    out.extend_from_slice(payload);
    Ok(out)
}

fn base_names() -> Value {
    json!({
        "embedding": "embed.weight",
        "experts": "mlp.experts",
        "head": "lm_head.weight",
        "layers": "layers."
    })
}

#[test]
fn fitq_rejects_empty_file_overflow_shapes_forbidden_meta_and_bad_values()
-> Result<(), Box<dyn Error>> {
    let tmp = TempDirGuard::new("hardening")?;

    // 1. 0-byte .fitq file must return UnsupportedFormat (not mmap InvalidShape).
    let empty_path = tmp.0.join("empty.fitq");
    fs::write(&empty_path, b"")?;
    assert!(matches!(
        FitqFile::open(&empty_path, false),
        Err(ModelError::UnsupportedFormat(_))
    ));

    // 2. Crafted plain8 shape [16, 1 << 60] overflows rows * cols to 0 in release mode if unchecked.
    let mut meta = Map::new();
    meta.insert("names".into(), base_names());
    meta.insert("tensor_sha256".into(), json!({"evil": "0".repeat(64)}));
    let tensors = json!({
        "evil": {
            "kind": "plain8",
            "layer": 0,
            "role": "other",
            "shape": [16u64, 1u64 << 60],
            "rot_in": 1,
            "rot_out": 1,
            "sign_in": null,
            "parts": { "s_row": [0, 32], "u8": [64, 0] }
        }
    });
    let crafted = build_signed_fitq(meta, &tensors, &[0u8; 64])?;
    let p_ovf = tmp.0.join("overflow_plain8.fitq");
    fs::write(&p_ovf, crafted)?;
    assert!(matches!(
        FitqFile::open(&p_ovf, false),
        Err(ModelError::UnsupportedFormat(_))
    ));

    // 3. Forbidden `meta.sizes` rejected even with valid signature.
    let exact_bytes = [1u8; 4];
    let exact_sha = {
        let mut h = Sha256::new();
        h.update(&exact_bytes);
        h.finalize_hex()
    };
    let mut meta = Map::new();
    meta.insert("names".into(), base_names());
    meta.insert("sizes".into(), json!({"total": 4}));
    meta.insert("tensor_sha256".into(), json!({"t": exact_sha}));
    let tensors = json!({
        "t": {
            "kind": "exact",
            "layer": -1,
            "role": "other",
            "shape": [4],
            "dtype": "U8",
            "parts": { "data": [0, 4] }
        }
    });
    let p_sizes = tmp.0.join("forbidden_sizes.fitq");
    fs::write(&p_sizes, build_signed_fitq(meta, &tensors, &exact_bytes)?)?;
    assert!(matches!(
        FitqFile::open(&p_sizes, false),
        Err(ModelError::UnsupportedFormat(_))
    ));

    // 4. Non-hex meta.tensor_sha256 rejected even when verify_hashes = false (§11.1).
    let mut meta = Map::new();
    meta.insert("names".into(), base_names());
    meta.insert("tensor_sha256".into(), json!({"t": "NOT_HEX_64"}));
    let tensors = json!({
        "t": {
            "kind": "exact",
            "layer": -1,
            "role": "other",
            "shape": [4],
            "dtype": "U8",
            "parts": { "data": [0, 4] }
        }
    });
    let p_hex = tmp.0.join("bad_tensor_hex.fitq");
    fs::write(&p_hex, build_signed_fitq(meta, &tensors, &exact_bytes)?)?;
    assert!(matches!(
        FitqFile::open(&p_hex, false),
        Err(ModelError::UnsupportedFormat(_))
    ));

    // 5. BOOL byte > 1 rejected (§11.1).
    let bad_bool = [0u8, 1u8, 2u8, 0u8];
    let bool_sha = {
        let mut h = Sha256::new();
        h.update(&bad_bool);
        h.finalize_hex()
    };
    let mut meta = Map::new();
    meta.insert("names".into(), base_names());
    meta.insert("tensor_sha256".into(), json!({"b": bool_sha}));
    let tensors = json!({
        "b": {
            "kind": "exact",
            "layer": -1,
            "role": "other",
            "shape": [4],
            "dtype": "BOOL",
            "parts": { "data": [0, 4] }
        }
    });
    let p_bool = tmp.0.join("bad_bool.fitq");
    fs::write(&p_bool, build_signed_fitq(meta, &tensors, &bad_bool)?)?;
    assert!(matches!(
        FitqFile::open(&p_bool, false),
        Err(ModelError::UnsupportedFormat(_))
    ));

    // 6. Unicode-escaped duplicate key rejected by strict json_scan.
    let dup_unicode = br#"{"a":1,"\u0061":2}"#;
    assert!(validate_no_dup_keys_and_top_spans(dup_unicode).is_err());

    // 7. Public API zero-col and overflow guards.
    assert!(unrotate_f64_to_f32(&[], 16, 0, Some(&[]), 2, None, 1).is_err());
    assert!(repack_tile_words(&[], 16, 1usize << 60, TrellisCode::T4).is_err());
    Ok(())
}

#[test]
fn fitq_source_files_verification_accepts_valid_and_rejects_traversal_and_mismatch()
-> Result<(), Box<dyn Error>> {
    let tmp = TempDirGuard::new("source_files")?;
    let cfg_body = br#"{"model_type":"qwen4_moe"}"#;
    fs::write(tmp.0.join("config.json"), cfg_body)?;
    let cfg_sha = {
        let mut h = Sha256::new();
        h.update(cfg_body);
        h.finalize_hex()
    };

    let payload = [1u8, 2, 3, 4];
    let p_sha = {
        let mut h = Sha256::new();
        h.update(&payload);
        h.finalize_hex()
    };
    let tensors = json!({
        "t": {
            "kind": "exact",
            "layer": -1,
            "role": "other",
            "shape": [4],
            "dtype": "U8",
            "parts": { "data": [0, 4] }
        }
    });

    // Valid companion file passes.
    let mut meta = Map::new();
    meta.insert("names".into(), base_names());
    meta.insert("tensor_sha256".into(), json!({"t": p_sha}));
    meta.insert(
        "source_files".into(),
        json!({"config.json": {"bytes": cfg_body.len(), "sha256": cfg_sha}}),
    );
    let ok_path = tmp.0.join("ok.fitq");
    fs::write(&ok_path, build_signed_fitq(meta, &tensors, &payload)?)?;
    let opened = FitqFile::open(&ok_path, true)?;
    assert!(opened.header().source_files.contains_key("config.json"));

    // Path traversal filename rejected.
    let mut meta_trav = Map::new();
    meta_trav.insert("names".into(), base_names());
    meta_trav.insert("tensor_sha256".into(), json!({"t": p_sha}));
    meta_trav.insert(
        "source_files".into(),
        json!({"../escape.json": {"bytes": cfg_body.len(), "sha256": cfg_sha}}),
    );
    let trav_path = tmp.0.join("trav.fitq");
    fs::write(
        &trav_path,
        build_signed_fitq(meta_trav, &tensors, &payload)?,
    )?;
    assert!(matches!(
        FitqFile::open(&trav_path, false),
        Err(ModelError::UnsupportedFormat(_))
    ));

    // Tampered companion file rejected.
    fs::write(tmp.0.join("config.json"), br#"{"model_type":"tampered"}"#)?;
    assert!(matches!(
        FitqFile::open(&ok_path, false),
        Err(ModelError::UnsupportedFormat(_))
    ));
    Ok(())
}

#[test]
fn oqh_v2_rejects_wrong_dtypes_overflow_and_zero_experts() -> Result<(), Box<dyn Error>> {
    // Overflow in osign_blocks * rot_out_usize and E == 0 rejected.
    assert!(
        deduce_oqh_v2_spec(
            "ovf",
            &[128, 32],
            &[128],
            &[1, 8],
            &[(1usize << 57) + 1, 4],
            None
        )
        .is_err()
    );
    assert!(
        deduce_oqh_v2_spec(
            "zero_e",
            &[0, 128, 32],
            &[0, 128],
            &[1, 8],
            &[0, 1, 4],
            None
        )
        .is_err()
    );

    // Malformed non-object omlx_oqh.tensors rejected.
    let bad_cfg = json!({"omlx_oqh": {"version": 2, "tensors": [1, 2, 3]}});
    assert!(matches!(
        OqhConfig::parse_from_root(&bad_cfg),
        Err(ModelError::UnsupportedFormat(_))
    ));

    // Bare "oqh_signs" key refused too.
    assert!(validate_no_oqh_v1_keys(["oqh_signs"]).is_err());

    // Wrong dtype in safetensors (tq_words stored as F32 instead of U32) refused cleanly.
    let b = oxil_backend::require_metal_backend!();
    let tmp = TempDirGuard::new("bad_dtype")?;
    let mut shard = SafetensorsShard::new_empty();
    let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    shard.insert(
        "p.tq_words",
        &b.tensor_from_f32(&vec![0.0_f32; 128 * 32], &TensorShape::new(vec![128, 32]))?,
    );
    shard.insert(
        "p.tq_rscale",
        &b.tensor_from_f32(&vec![0.01_f32; 128], &TensorShape::new(vec![128]))?,
    );
    shard.insert(
        "p.tq_isign",
        &b.tensor_from_raw_bytes(
            &u32_bytes(&[0u32; 8]),
            &TensorShape::new(vec![1, 8]),
            RawDType::U32,
        )?,
    );
    shard.insert(
        "p.tq_osign",
        &b.tensor_from_raw_bytes(
            &u32_bytes(&[0u32; 4]),
            &TensorShape::new(vec![1, 4]),
            RawDType::U32,
        )?,
    );
    shard.save(&tmp.0.join("model.safetensors"))?;
    let mut store = WeightStore::open(&tmp.0)?;
    let err = store.take_linear("p", &QuantizationMap::default());
    assert!(matches!(err, Err(ModelError::UnsupportedFormat(_))));
    Ok(())
}

#[test]
fn trellis_row_fusion_refuses_sub_32_out_features_when_osign_present() -> Result<(), Box<dyn Error>>
{
    let b = oxil_backend::require_metal_backend!();
    let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let make_trellis_16 = || -> Result<LinearWeights, Box<dyn Error>> {
        // N = 16, K = 128, rot_out = 16 (divides 16, NOT 32!) -> osign has 16 unused high bits.
        let words = b.tensor_from_raw_bytes(
            &u32_bytes(&vec![0u32; 16 * 16]),
            &TensorShape::new(vec![16, 16]),
            RawDType::U32,
        )?;
        let rscale = b.tensor_from_f32(&[0.02_f32; 16], &TensorShape::new(vec![16]))?;
        let isign_vals = [0x1234_5678u32; 4];
        let isign = b.tensor_from_raw_bytes(
            &u32_bytes(&isign_vals),
            &TensorShape::new(vec![1, 4]),
            RawDType::U32,
        )?;
        let osign = b.tensor_from_raw_bytes(
            &u32_bytes(&[0x0000_AAAAu32]),
            &TensorShape::new(vec![1]),
            RawDType::U32,
        )?;
        Ok(LinearWeights::Trellis(Box::new(TrellisLinear {
            code: TrellisCode::T4,
            out_features: 16,
            in_features: 128,
            rot_in: 128,
            rot_out: 16,
            words,
            rscale,
            isign: Some(isign),
            osign: Some(osign),
            isign_digest: hash_u32_slice_blake3(&isign_vals),
        })))
    };

    let t1 = make_trellis_16()?;
    let t2 = make_trellis_16()?;
    let fused = fuse_linears_along_rows(&b, vec![t1, t2])?;
    // Must stay unfused in ConcatRows to avoid embedding 16 zero pad bits inside the osign stream!
    let LinearWeights::ConcatRows(parts) = fused else {
        return Err("expected sub-32 osign trellis pair to remain unfused in ConcatRows".into());
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].out_rows(), 16);
    assert_eq!(parts[1].out_rows(), 16);
    Ok(())
}
