//! Full FITQ v1.0 golden container conformance (`rows.fitq`, `ends.fitq`, `drafter.fitq`),
//! §11.1 negative refusal suite, `oQh` v1 refusal, `oQh` v2 loader, and safe trellis row fusion.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, RawDType, SafetensorsShard, TensorShape};
use oxil_models::fitq::sha256::Sha256;
use oxil_models::fitq::{
    DecodedFitqTensor, FitqFile, FitqTensorKind, OqhConfig, TrellisCode, deduce_oqh_v2_spec,
    dequantize_oqh_v2_dense_cpu, repack_tile_words, rowwise_ok,
};
use oxil_models::{
    LinearWeights, ModelConfig, ModelError, QuantizationMap, SwitchLinearWeights, WeightStore,
    fuse_linears_along_rows, fuse_switch_linears_along_rows,
};
use serde_json::Value;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "oxil_fitq_test_{tag}_{}_{nanos}",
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

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fitq")
}

fn sha256_f32_le(vals: &[f32]) -> String {
    let mut h = Sha256::new();
    for &v in vals {
        h.update(&v.to_le_bytes());
    }
    h.finalize_hex()
}

fn decode_base64_std(input: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    fn val(byte: u8) -> Option<u8> {
        match byte {
            b'A'..=b'Z' => Some(byte - b'A'),
            b'a'..=b'z' => Some(byte - b'a' + 26),
            b'0'..=b'9' => Some(byte - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !bytes.len().is_multiple_of(4) {
        return Err("invalid base64 length".into());
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for quad in bytes.as_chunks::<4>().0 {
        let q0 = val(quad[0]).ok_or("bad base64 char")?;
        let q1 = val(quad[1]).ok_or("bad base64 char")?;
        out.push((q0 << 2) | (q1 >> 4));
        if quad[2] != b'=' {
            let q2 = val(quad[2]).ok_or("bad base64 char")?;
            out.push((q1 << 4) | (q2 >> 2));
            if quad[3] != b'=' {
                let q3 = val(quad[3]).ok_or("bad base64 char")?;
                out.push((q2 << 6) | q3);
            }
        }
    }
    Ok(out)
}

#[test]
fn fitq_all_three_golden_containers_match_expected_json_exact() -> Result<(), Box<dyn Error>> {
    let dir = fixture_dir();
    let expected_raw = fs::read_to_string(dir.join("EXPECTED.json"))?;
    let expected: Value = serde_json::from_str(&expected_raw)?;
    assert_eq!(
        expected.get("format").and_then(Value::as_str),
        Some("fitq-golden/1")
    );
    let files = expected
        .get("files")
        .and_then(Value::as_object)
        .ok_or("EXPECTED.json missing files object")?;
    assert_eq!(
        files.len(),
        3,
        "expected rows.fitq, ends.fitq, drafter.fitq"
    );

    for (rel_name, entry) in files {
        let path = dir.join(rel_name);
        let raw_bytes = fs::read(&path)?;
        let mut fh = Sha256::new();
        fh.update(&raw_bytes);
        assert_eq!(
            Some(fh.finalize_hex().as_str()),
            entry.get("file_sha256").and_then(Value::as_str),
            "{rel_name}: file_sha256 mismatch"
        );
        assert_eq!(
            Some(raw_bytes.len() as u64),
            entry.get("bytes").and_then(Value::as_u64),
            "{rel_name}: byte size mismatch"
        );

        let fitq = FitqFile::open(&path, true)?;
        let exp_tensors = entry
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or("missing tensors map")?;
        assert_eq!(
            fitq.header().tensors.len(),
            exp_tensors.len(),
            "{rel_name}: tensor count mismatch"
        );

        for (tname, texp) in exp_tensors {
            let decoded = fitq.decode_tensor_cpu(tname)?;
            match decoded {
                DecodedFitqTensor::Matrix {
                    shape,
                    rotated,
                    orig,
                } => {
                    assert_eq!(
                        Some(sha256_f32_le(&rotated).as_str()),
                        texp.get("rotated_f32_sha256").and_then(Value::as_str),
                        "{rel_name}/{tname}: rotated_f32_sha256 mismatch"
                    );
                    let b64 = texp
                        .get("orig_f32_b64")
                        .and_then(Value::as_str)
                        .ok_or("missing orig_f32_b64")?;
                    let ref_bytes = decode_base64_std(b64)?;
                    let ref_f32: Vec<f32> = ref_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes)
                        .collect();
                    assert!(
                        rowwise_ok(&orig, &ref_f32, shape[0], shape[1]),
                        "{rel_name}/{tname}: orig matrix failed FITQ §7.4 rowwise_ok"
                    );
                }
                DecodedFitqTensor::Table { values, .. } => {
                    assert_eq!(
                        Some(sha256_f32_le(&values).as_str()),
                        texp.get("values_f32_sha256").and_then(Value::as_str),
                        "{rel_name}/{tname}: values_f32_sha256 mismatch"
                    );
                }
                DecodedFitqTensor::Exact { raw, .. } => {
                    let mut h = Sha256::new();
                    h.update(&raw);
                    assert_eq!(
                        Some(h.finalize_hex().as_str()),
                        texp.get("raw_sha256").and_then(Value::as_str),
                        "{rel_name}/{tname}: raw_sha256 mismatch"
                    );
                }
                DecodedFitqTensor::Signs { neg, .. } => {
                    let mut h = Sha256::new();
                    h.update(&neg);
                    assert_eq!(
                        Some(h.finalize_hex().as_str()),
                        texp.get("neg_sha256").and_then(Value::as_str),
                        "{rel_name}/{tname}: neg_sha256 mismatch"
                    );
                }
            }
        }
    }

    // Verify drafter.fitq metadata parses cleanly.
    let drafter = FitqFile::open(&dir.join("drafter.fitq"), true)?;
    let dmeta = drafter
        .header()
        .drafter
        .as_ref()
        .ok_or("drafter.fitq must expose meta.drafter")?;
    assert!(dmeta.target_model_type.is_some());
    assert!(dmeta.target_config_sha256.is_some());
    Ok(())
}

fn write_and_assert_refused(
    tmp: &Path,
    name: &str,
    mutated: &[u8],
    verify_hashes: bool,
) -> Result<(), Box<dyn Error>> {
    let p = tmp.join(name);
    fs::write(&p, mutated)?;
    let res = FitqFile::open(&p, verify_hashes);
    assert!(
        matches!(res, Err(ModelError::UnsupportedFormat(_))),
        "expected FITQ refusal for {name}, got {:?}",
        res.err()
    );
    Ok(())
}

#[test]
fn fitq_section_11_1_negative_fault_injection_suite() -> Result<(), Box<dyn Error>> {
    let dir = fixture_dir();
    let tmp = TempDirGuard::new("neg")?;
    let rows_orig = fs::read(dir.join("rows.fitq"))?;
    let ends_orig = fs::read(dir.join("ends.fitq"))?;
    let rows_file = FitqFile::open(&dir.join("rows.fitq"), false)?;
    let ends_file = FitqFile::open(&dir.join("ends.fitq"), false)?;

    // 1. Bad magic.
    let mut bad = rows_orig.clone();
    bad[0] = b'X';
    write_and_assert_refused(&tmp.0, "bad_magic.fitq", &bad, false)?;

    // 2. Unsupported container version 2.
    let mut bad = rows_orig.clone();
    bad[4..8].copy_from_slice(&2u32.to_le_bytes());
    write_and_assert_refused(&tmp.0, "bad_ver.fitq", &bad, false)?;

    // 3. Bad header alignment (16 + H not multiple of 64).
    let mut bad = rows_orig.clone();
    let h = u64::from_le_bytes(bad[8..16].try_into()?);
    bad[8..16].copy_from_slice(&(h + 8).to_le_bytes());
    write_and_assert_refused(&tmp.0, "bad_align.fitq", &bad, false)?;

    // 4. Trailing byte after last part.
    let mut bad = rows_orig.clone();
    bad.push(0);
    write_and_assert_refused(&tmp.0, "trailing.fitq", &bad, false)?;

    // 5. Truncated payload.
    let bad = &rows_orig[..rows_orig.len() - 1];
    write_and_assert_refused(&tmp.0, "truncated.fitq", bad, false)?;

    // 6. Corrupted header signature byte.
    let mut bad = rows_orig.clone();
    let sig_pos = bad
        .windows(12)
        .position(|w| w == b"\"signature\":")
        .ok_or("signature field not found")?;
    let digit_pos = sig_pos + 13;
    bad[digit_pos] = if bad[digit_pos] == b'0' { b'1' } else { b'0' };
    write_and_assert_refused(&tmp.0, "bad_sig.fitq", &bad, false)?;

    // 7. Duplicate key inside header JSON (replacing valid padding space would fail sig too;
    //    test json_scan directly as well as mutated file).
    let dup_json = br#"{"format":"FITQ","version":1,"version":1,"meta":{},"tensors":{}}"#;
    assert!(oxil_models::fitq::json_scan::validate_no_dup_keys_and_top_spans(dup_json).is_err());

    // 8. Corrupted payload byte caught by tensor_sha256 when verify_hashes = true.
    let mut bad = rows_orig.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x01;
    write_and_assert_refused(&tmp.0, "bad_payload_sha.fitq", &bad, true)?;

    // 9. Zero f16 scale caught even when verify_hashes = false (§11.1 value rule).
    let (scale_name, _) = rows_file
        .header()
        .tensors
        .iter()
        .find(|(_, r)| r.parts.contains_key("scale"))
        .ok_or("rows.fitq missing tensor with scale part")?;
    let (scale_off, _) = rows_file.absolute_part_offset(scale_name, "scale")?;
    let mut bad = rows_orig.clone();
    bad[scale_off] = 0;
    bad[scale_off + 1] = 0;
    write_and_assert_refused(&tmp.0, "zero_scale.fitq", &bad, false)?;

    // 10. NaN f16 scale caught even when verify_hashes = false.
    let mut bad = rows_orig.clone();
    bad[scale_off] = 0x01;
    bad[scale_off + 1] = 0x7E;
    write_and_assert_refused(&tmp.0, "nan_scale.fitq", &bad, false)?;

    // 10b. Zero s_row on packed matrix in ends.fitq caught even when verify_hashes = false.
    let (srow_name, _) = ends_file
        .header()
        .tensors
        .iter()
        .find(|(_, r)| r.parts.contains_key("s_row"))
        .ok_or("ends.fitq missing tensor with s_row part")?;
    let (srow_off, _) = ends_file.absolute_part_offset(srow_name, "s_row")?;
    let mut bad = ends_orig.clone();
    bad[srow_off] = 0;
    bad[srow_off + 1] = 0;
    write_and_assert_refused(&tmp.0, "zero_srow.fitq", &bad, false)?;

    // 11. Non-zero pad bit in packedrow tail piece (t2p5 with d=32 or d=160).
    let (t2p5_row_name, _) = rows_file
        .header()
        .tensors
        .iter()
        .find(|(_, r)| {
            matches!(
                r.kind,
                FitqTensorKind::PackedRow {
                    code: TrellisCode::T2p5,
                    ..
                }
            ) && (r.shape[1] % 256) == 32
        })
        .ok_or("rows.fitq missing t2p5 d%256==32 packedrow")?;
    let (streams_off, streams_nb) = rows_file.absolute_part_offset(t2p5_row_name, "streams")?;
    let mut bad = rows_orig.clone();
    // Low byte of the last u32 word in the final row's 3-word tail holds pad bits.
    bad[streams_off + streams_nb - 4] |= 0x01;
    write_and_assert_refused(&tmp.0, "nonzero_pad.fitq", &bad, false)?;

    // 12. Non-zero gap byte between aligned parts in ends.fitq.
    let mut gap_pos = None;
    let mut prev_end = 16 + ends_file.header().header_len;
    for (tname, rec) in &ends_file.header().tensors {
        for pname in rec.parts.keys() {
            let (off, nb) = ends_file.absolute_part_offset(tname, pname)?;
            if off > prev_end {
                gap_pos = Some(prev_end);
                break;
            }
            prev_end = off + nb;
        }
        if gap_pos.is_some() {
            break;
        }
    }
    let gap = gap_pos.ok_or("ends.fitq should contain at least one alignment gap")?;
    let mut bad = ends_orig;
    bad[gap] = 0xFF;
    write_and_assert_refused(&tmp.0, "nonzero_gap.fitq", &bad, false)?;

    // 13. Folder with multiple .fitq files MUST be refused (§2, §11.1).
    let multi_dir = tmp.0.join("multi");
    fs::create_dir_all(&multi_dir)?;
    fs::write(multi_dir.join("a.fitq"), &rows_orig)?;
    fs::write(multi_dir.join("b.fitq"), &rows_orig)?;
    assert!(matches!(
        FitqFile::open(&multi_dir, false),
        Err(ModelError::UnsupportedFormat(_))
    ));
    Ok(())
}

#[test]
fn oqh_v1_is_refused_in_both_config_and_safetensors_store() -> Result<(), Box<dyn Error>> {
    let v1_json = r#"{
        "model_type": "qwen4_moe",
        "omlx_oqh": {
            "version": 1,
            "tensors": {
                "model.layers.0.self_attn.q_proj": { "bits": 4, "block": 256 }
            }
        }
    }"#;
    let err = ModelConfig::from_json_str("legacy-v1", v1_json);
    assert!(matches!(err, Err(ModelError::UnsupportedFormat(_))));

    let b = oxil_backend::require_metal_backend!();
    let tmp = TempDirGuard::new("oqh_v1_key")?;
    let mut shard = SafetensorsShard::new_empty();
    shard.insert(
        "model.layers.0.self_attn.q_proj.oqh_signs",
        &b.tensor_from_f32(&[1.0; 16], &TensorShape::new(vec![1, 16]))?,
    );
    shard.save(&tmp.0.join("model.safetensors"))?;
    let res = WeightStore::open(&tmp.0);
    assert!(matches!(res, Err(ModelError::UnsupportedFormat(_))));
    Ok(())
}

#[test]
fn oqh_v2_schema_deduction_loader_cpu_dequant_and_safe_row_fusion() -> Result<(), Box<dyn Error>> {
    // 1. Validate OqhConfig v2 parsing + self-describing shape deduction for dense & MoE.
    let v2_cfg = serde_json::json!({
        "omlx_oqh": {
            "version": 2,
            "tensors": {
                "language_model.model.layers.0.linear_attn.in_proj_qkv": { "code": "t6" },
                "language_model.model.layers.0.mlp.switch_mlp.gate_up_proj": { "code": "t3p5" },
                "language_model.model.layers.0.mlp.switch_mlp.down_proj": { "code": "t3p5" }
            }
        }
    });
    let oqh = OqhConfig::parse_from_root(&v2_cfg)?.ok_or("expected OqhConfig")?;
    assert_eq!(oqh.version, 2);
    assert_eq!(
        oqh.resolve("model.layers.0.linear_attn.in_proj_qkv"),
        Some(TrellisCode::T6)
    );
    let qkv_spec = deduce_oqh_v2_spec(
        "in_proj_qkv",
        &[8192, 384],
        &[8192],
        &[1, 64],
        &[64, 4],
        Some(TrellisCode::T6),
    )?;
    assert_eq!(
        (
            qkv_spec.code,
            qkv_spec.out_features,
            qkv_spec.in_features,
            qkv_spec.rot_in,
            qkv_spec.rot_out
        ),
        (TrellisCode::T6, 8192, 2048, 2048, 128)
    );
    let gu_spec = deduce_oqh_v2_spec(
        "switch_mlp.gate_up_proj",
        &[256, 1024, 224],
        &[256, 1024],
        &[1, 64],
        &[256, 8, 4],
        Some(TrellisCode::T3p5),
    )?;
    assert!(gu_spec.shared_isign);
    assert_eq!(gu_spec.num_experts, Some(256));
    let dn_spec = deduce_oqh_v2_spec(
        "switch_mlp.down_proj",
        &[256, 2048, 56],
        &[256, 2048],
        &[256, 1, 16],
        &[256, 16, 4],
        Some(TrellisCode::T3p5),
    )?;
    assert!(!dn_spec.shared_isign);
    assert_eq!(dn_spec.rot_in, 512);

    // 2. End-to-end synthetic oQh v2 safetensors load + safe row fusion (shared vs distinct isign).
    let b = oxil_backend::require_metal_backend!();
    let tmp = TempDirGuard::new("oqh_v2_load")?;
    let (n, k, code) = (128usize, 256usize, TrellisCode::T4);
    let w_cols = (k * code.tile_words()) / 256; // 32
    let n_words = (n / 16) * (k / 16) * code.tile_words();
    let n_words_u32 = u32::try_from(n_words)?;
    let canonical_a: Vec<u32> = (0..n_words_u32)
        .map(|i| i.wrapping_mul(0x9E37_79B9))
        .collect();
    let canonical_b: Vec<u32> = (0..n_words_u32)
        .map(|i| i.wrapping_mul(0x7F4A_7C15) ^ 0x55AA_55AA)
        .collect();
    let repacked_a = repack_tile_words(&canonical_a, n, k, code)?;
    let repacked_b = repack_tile_words(&canonical_b, n, k, code)?;
    let rscale_a = vec![0.02_f32; n];
    let rscale_b = vec![0.03_f32; n];
    let isign_shared = vec![0xA5A5_5A5Au32; k / 32];
    let isign_distinct = vec![0x1234_5678u32; k / 32];
    let osign_a = vec![0x0F0F_F0F0u32; n / 32];
    let osign_b = vec![0x3333_CCCCu32; n / 32];

    let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut shard = SafetensorsShard::new_empty();
    for (name, rep, rs, isig, osig) in [
        ("a", &repacked_a, &rscale_a, &isign_shared, &osign_a),
        ("b", &repacked_b, &rscale_b, &isign_shared, &osign_b),
        ("c", &repacked_b, &rscale_b, &isign_distinct, &osign_b),
    ] {
        shard.insert(
            &format!("{name}.tq_words"),
            &b.tensor_from_raw_bytes(
                &u32_bytes(rep),
                &TensorShape::new(vec![n, w_cols]),
                RawDType::U32,
            )?,
        );
        shard.insert(
            &format!("{name}.tq_rscale"),
            &b.tensor_from_f32(rs, &TensorShape::new(vec![n]))?,
        );
        shard.insert(
            &format!("{name}.tq_isign"),
            &b.tensor_from_raw_bytes(
                &u32_bytes(isig),
                &TensorShape::new(vec![1, k / 32]),
                RawDType::U32,
            )?,
        );
        shard.insert(
            &format!("{name}.tq_osign"),
            &b.tensor_from_raw_bytes(
                &u32_bytes(osig),
                &TensorShape::new(vec![1, n / 32]),
                RawDType::U32,
            )?,
        );
    }
    // Also add a 2-expert stacked MoE trellis pair sharing isign.
    let e = 2usize;
    let moe_words: Vec<u32> = repacked_a
        .iter()
        .chain(repacked_b.iter())
        .copied()
        .collect();
    let moe_rscale: Vec<f32> = rscale_a.iter().chain(rscale_b.iter()).copied().collect();
    let moe_osign: Vec<u32> = osign_a.iter().chain(osign_b.iter()).copied().collect();
    for pfx in ["moe_gate", "moe_up"] {
        shard.insert(
            &format!("{pfx}.tq_words"),
            &b.tensor_from_raw_bytes(
                &u32_bytes(&moe_words),
                &TensorShape::new(vec![e, n, w_cols]),
                RawDType::U32,
            )?,
        );
        shard.insert(
            &format!("{pfx}.tq_rscale"),
            &b.tensor_from_f32(&moe_rscale, &TensorShape::new(vec![e, n]))?,
        );
        shard.insert(
            &format!("{pfx}.tq_isign"),
            &b.tensor_from_raw_bytes(
                &u32_bytes(&isign_shared),
                &TensorShape::new(vec![1, k / 32]),
                RawDType::U32,
            )?,
        );
        shard.insert(
            &format!("{pfx}.tq_osign"),
            &b.tensor_from_raw_bytes(
                &u32_bytes(&moe_osign),
                &TensorShape::new(vec![e, 1, n / 32]),
                RawDType::U32,
            )?,
        );
    }
    shard.save(&tmp.0.join("model.safetensors"))?;
    fs::write(
        tmp.0.join("config.json"),
        r#"{"omlx_oqh":{"version":2,"tensors":{"a":{"code":"t4"},"b":{"code":"t4"},"c":{"code":"t4"},"moe_gate":{"code":"t4"},"moe_up":{"code":"t4"}}}}"#,
    )?;

    let mut store = WeightStore::open(&tmp.0)?;
    assert!(store.has_linear("a"));
    let quant = QuantizationMap::default();
    let la = store.take_linear("a", &quant)?;
    let lb = store.take_linear("b", &quant)?;
    let lc = store.take_linear("c", &quant)?;
    assert_eq!(la.out_rows(), n);

    // Same isign (a + b) fuses into ONE TrellisLinear [256, 256]; distinct isign (c, like ple.key/value)
    // stays separate in ConcatRows([Trellis(256), Trellis(128)])!
    let fused = fuse_linears_along_rows(&b, vec![la, lb, lc])?;
    assert_eq!(fused.out_rows(), 3 * n);
    let LinearWeights::ConcatRows(parts) = fused else {
        return Err("expected ConcatRows([Trellis(a+b), Trellis(c)])".into());
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].out_rows(), 2 * n);
    assert_eq!(parts[1].out_rows(), n);

    // Verify fused CPU dequantization equals exact vertical concatenation of a and b.
    let mut fused_rep = repacked_a.clone();
    fused_rep.extend_from_slice(&repacked_b);
    let mut fused_rscales = rscale_a.clone();
    fused_rscales.extend_from_slice(&rscale_b);
    let mut fused_osigns = osign_a.clone();
    fused_osigns.extend_from_slice(&osign_b);
    let mat_a = dequantize_oqh_v2_dense_cpu(
        &repacked_a,
        &rscale_a,
        &isign_shared,
        &osign_a,
        code,
        n,
        k,
        k,
        128,
    )?;
    let mat_b = dequantize_oqh_v2_dense_cpu(
        &repacked_b,
        &rscale_b,
        &isign_shared,
        &osign_b,
        code,
        n,
        k,
        k,
        128,
    )?;
    let mat_fused = dequantize_oqh_v2_dense_cpu(
        &fused_rep,
        &fused_rscales,
        &isign_shared,
        &fused_osigns,
        code,
        2 * n,
        k,
        k,
        128,
    )?;
    assert_eq!(&mat_fused[..n * k], mat_a.as_slice());
    assert_eq!(&mat_fused[n * k..], mat_b.as_slice());

    // Switch linear trellis fusion along axis=1.
    let mg = store.take_switch_linear("moe_gate", &quant)?;
    let mu = store.take_switch_linear("moe_up", &quant)?;
    let fused_moe = fuse_switch_linears_along_rows(&b, mg, mu)?;
    let SwitchLinearWeights::Trellis(tm) = fused_moe else {
        return Err("expected fused SwitchLinearWeights::Trellis".into());
    };
    assert_eq!(
        (tm.num_experts, tm.out_features, tm.in_features),
        (e, 2 * n, k)
    );
    assert_eq!(tm.words.shape(), vec![e, 2 * n, w_cols]);
    Ok(())
}
