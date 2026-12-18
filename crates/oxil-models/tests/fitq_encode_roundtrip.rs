//! End-to-end conformance, roundtrip, SQNR, zero-row §11.1, `.fitq` container, and `oQh` v2
//! verification suite for OXIL's FITQ v1.0 Trellis + Hadamard offline encoder.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

use oxil_models::SafetensorsMmap;
use oxil_models::fitq::{
    CpuTrellisBackend, DecodedFitqTensor, FITQ_MAX_SCALE_F16, FITQ_MIN_SCALE_F16, FitqEffort,
    FitqExactDType, FitqFile, FitqNames, FitqTensorKind, FitqTileBackend, FitqWriterBuilder,
    MetalTrellisBackend, OqhConfig, OqhV2ShardWriter, TrellisCode, TrellisScratch,
    best_f16_ls_scale, check_ring_pad_bits, deduce_oqh_v2_spec, dequantize_oqh_v2_dense_cpu,
    encode_packed_matrix, encode_packedrow_table, encode_plain8_matrix, encode_ring,
    encode_u8_rows, f16_is_finite, f16_is_zero, f16_to_f32, f32_to_f16_rne, f32_to_fitq_scale_f16,
    generate_signs, pack_signs, rotate_f64_to_f32, rowwise_ok, unpack_signs, unrotate_f64_to_f32,
};

struct SplitMix(u64);

impl SplitMix {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f64_01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    #[allow(clippy::cast_possible_truncation)]
    fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f64_01().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_f64_01();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn temp_test_dir(tag: &str) -> Result<PathBuf, Box<dyn Error>> {
    let dir = std::env::temp_dir().join(format!(
        "oxil_fitq_enc_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[test]
fn hadamard_rotate_and_unrotate_are_exact_inverses() -> Result<(), Box<dyn Error>> {
    let mut rng = SplitMix::new(0x51A1_0001);
    for (rows, cols, rot_in, rot_out) in [
        (32, 64, 64, 32),
        (128, 256, 256, 128),
        (128, 256, 128, 1),
        (64, 128, 1, 64),
    ] {
        let orig: Vec<f32> = (0..rows * cols)
            .map(|_| rng.next_normal_f32() * 0.04)
            .collect();
        let (sin_f, sin_w) = generate_signs(cols, 7, "in")?;
        let (sout_f, sout_w) = generate_signs(rows, 9, "out")?;
        assert_eq!(unpack_signs(&sin_w, cols)?, sin_f);
        assert_eq!(unpack_signs(&sout_w, rows)?, sout_f);
        assert_eq!(pack_signs(&sin_f)?, sin_w);

        let sin_opt = (rot_in > 1).then_some(sin_f.as_slice());
        let sout_opt = (rot_out > 1).then_some(sout_f.as_slice());
        let rot = rotate_f64_to_f32(&orig, rows, cols, sin_opt, rot_in, sout_opt, rot_out)?;
        let back = unrotate_f64_to_f32(&rot, rows, cols, sin_opt, rot_in, sout_opt, rot_out)?;
        assert!(
            rowwise_ok(&back, &orig, rows, cols),
            "rotate/unrotate roundtrip failed for [{rows},{cols}] rot=({rot_in},{rot_out})"
        );
    }
    Ok(())
}

#[test]
fn f16_scale_encoding_enforces_section_11_1_invariants() {
    for special in [
        0.0_f32,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-30,
    ] {
        let bits = f32_to_fitq_scale_f16(special);
        assert!(f16_is_finite(bits));
        assert!(!f16_is_zero(bits));
    }
    assert_eq!(f32_to_fitq_scale_f16(0.0), FITQ_MIN_SCALE_F16);
    assert_eq!(f32_to_fitq_scale_f16(f32::INFINITY), FITQ_MAX_SCALE_F16);
    assert_eq!(f32_to_fitq_scale_f16(1e9), FITQ_MAX_SCALE_F16);
    // Exact subnormal RNE boundary checks on [2^-25, 2^-24).
    assert_eq!(f32_to_f16_rne(0.75 * 2.0_f32.powi(-24)), 0x0001);
    assert_eq!(f32_to_f16_rne(2.0_f32.powi(-25)), 0x0000);
    assert_eq!(f32_to_f16_rne(-0.75 * 2.0_f32.powi(-24)), 0x8001);
    // Overflow-free LS scale polish on huge finite operands (`1e307/1e303 = 1e4` exact,
    // `1e307/1e301 = 1e6` clamped to `FITQ_MAX_SCALE_F16` without `s^2 * denom` f64 overflow).
    assert_eq!(best_f16_ls_scale(1e307, 1e303), f32_to_f16_rne(10_000.0));
    assert_eq!(best_f16_ls_scale(1e307, 1e301), FITQ_MAX_SCALE_F16);
    assert_eq!(best_f16_ls_scale(1.0, 0.0), FITQ_MIN_SCALE_F16);
    for val in [1e-4_f32, 0.015_625, 0.123_456, 1.0, 3.5, 1024.0, 65504.0] {
        let bits = f32_to_f16_rne(val);
        let back = f16_to_f32(bits);
        assert!((back - val).abs() <= val * 0.002 + 1e-6);
    }
}

#[test]
fn encode_handles_non_finite_and_extreme_outliers_without_panic() -> Result<(), Box<dyn Error>> {
    let mut rng = SplitMix::new(0x51A1_0005);
    let (rows, cols) = (128usize, 128usize);
    let mut weights: Vec<f32> = (0..rows * cols)
        .map(|_| rng.next_normal_f32() * 0.03)
        .collect();
    weights[0] = f32::NAN;
    weights[17] = f32::INFINITY;
    weights[33] = f32::NEG_INFINITY;
    weights[128 + 5] = 1e25_f32;
    let (sin_f, _) = generate_signs(cols, 77, "outlier.in")?;
    let (sout_f, _) = generate_signs(rows, 77, "outlier.out")?;
    let backend = CpuTrellisBackend::default();
    let enc = encode_packed_matrix(
        &weights,
        rows,
        cols,
        TrellisCode::T4,
        128,
        128,
        Some(&sin_f),
        Some(&sout_f),
        FitqEffort::Fast,
        &backend,
    )?;
    assert_eq!(enc.s_row_f16.len(), rows);
    for &b in &enc.s_row_f16 {
        assert!(f16_is_finite(b) && !f16_is_zero(b));
    }

    let mut scratch = TrellisScratch::new();
    let tgts = vec![0.0_f32; 32];
    let mut out = vec![0u32; oxil_models::fitq::row_words(32, TrellisCode::T4)?];
    assert!(
        encode_ring(
            &tgts,
            &[-1.0_f32; 8],
            TrellisCode::T4,
            FitqEffort::Fast,
            &mut scratch,
            &mut out
        )
        .is_err()
    );
    assert!(
        encode_ring(
            &tgts,
            &[f32::NAN; 8],
            TrellisCode::T4,
            FitqEffort::Fast,
            &mut scratch,
            &mut out
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn fitq_writer_rejects_invalid_schemas_and_cleans_tmp_on_drop() -> Result<(), Box<dyn Error>> {
    let dir = temp_test_dir("fitq_reject")?;
    let good_names = FitqNames {
        embedding: "embed.weight".into(),
        experts: "mlp.experts".into(),
        head: "lm_head.weight".into(),
        layers: "layers.".into(),
    };
    let bad_names = FitqNames {
        embedding: String::new(),
        ..good_names.clone()
    };
    let bad_builder = FitqWriterBuilder::new(bad_names);
    assert!(bad_builder.begin_stream(&dir.join("bad.fitq")).is_err());

    let mut b = FitqWriterBuilder::new(good_names.clone());
    assert!(
        b.declare_tensor(
            "bad.packed",
            0,
            "linear",
            vec![17, 17],
            FitqTensorKind::Packed {
                code: TrellisCode::T4,
                effort: "0".into(),
                unit: TrellisCode::T4.default_unit(),
                rot_in: 128,
                rot_out: 1,
                sign_in: None,
            },
        )
        .is_err()
    );
    assert!(
        b.declare_tensor(
            "bad.rot0",
            0,
            "linear",
            vec![128, 128],
            FitqTensorKind::Packed {
                code: TrellisCode::T4,
                effort: "0".into(),
                unit: TrellisCode::T4.default_unit(),
                rot_in: 0,
                rot_out: 1,
                sign_in: None,
            },
        )
        .is_err()
    );

    // Dotfile `".fitq"` and uppercase `"MODEL.FITQ"` must be rejected in `meta.source_files`.
    fs::write(dir.join(".fitq"), b"nope")?;
    fs::write(dir.join("MODEL.FITQ"), b"nope")?;
    let mut dot_b = FitqWriterBuilder::new(good_names.clone());
    assert!(dot_b.add_source_file(&dir, ".fitq").is_err());
    assert!(dot_b.add_source_file(&dir, "MODEL.FITQ").is_err());

    // Dropping an unfinished stream writer must clean up its `.tmp` sibling file,
    // and writing truncated PackedRow streams must return `Err` without panic.
    let mut drop_b = FitqWriterBuilder::new(good_names);
    drop_b.declare_tensor(
        "ple",
        0,
        "table",
        vec![2, 64],
        FitqTensorKind::PackedRow {
            code: TrellisCode::T3p5,
            effort: "0".into(),
            unit: TrellisCode::T3p5.default_unit(),
        },
    )?;
    let out_path = dir.join("aborted.fitq");
    let tmp_path = dir.join("aborted.fitq.tmp");
    {
        let mut sw = drop_b.begin_stream(&out_path)?;
        assert!(tmp_path.exists());
        let short_streams = vec![0u8; 4];
        let scales = vec![0x01u8, 0x00, 0x01, 0x00];
        assert!(
            sw.write_tensor_parts(
                "ple",
                &BTreeMap::from([
                    ("scale", scales.as_slice()),
                    ("streams", short_streams.as_slice()),
                ]),
            )
            .is_err()
        );
    }
    assert!(!tmp_path.exists(), ".tmp file leaked after Drop");
    assert!(!out_path.exists());
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn all_seven_trellis_codes_hit_sota_gaussian_sqnr_and_zero_pad_bits() -> Result<(), Box<dyn Error>>
{
    let mut rng = SplitMix::new(0x51A1_0002);
    let rows = 128usize;
    let cols = 128usize;
    let weights: Vec<f32> = (0..rows * cols)
        .map(|_| rng.next_normal_f32() * 0.03)
        .collect();
    let (sin_f, _) = generate_signs(cols, 42, "sin")?;
    let (sout_f, _) = generate_signs(rows, 42, "sout")?;
    let backend = CpuTrellisBackend::default();

    let min_sqnr = [
        (TrellisCode::T2, 10.6_f64),
        (TrellisCode::T2p5, 13.4_f64),
        (TrellisCode::T3, 16.0_f64),
        (TrellisCode::T3p5, 19.3_f64),
        (TrellisCode::T4, 22.6_f64),
        (TrellisCode::T5, 28.5_f64),
        (TrellisCode::T6, 34.0_f64),
    ];

    for (code, floor_db) in min_sqnr {
        let enc = encode_packed_matrix(
            &weights,
            rows,
            cols,
            code,
            128,
            128,
            Some(&sin_f),
            Some(&sout_f),
            FitqEffort::Standard,
            &backend,
        )?;
        assert!(
            enc.sqnr_db >= floor_db,
            "{}: SQNR {:.2} dB < expected {:.2} dB",
            code.as_str(),
            enc.sqnr_db,
            floor_db
        );
        for &bits in &enc.s_row_f16 {
            assert!(f16_is_finite(bits) && !f16_is_zero(bits));
        }
        // Check pad bits on every tail ring length (32..=224) for packedrow compliance.
        let mut scratch = TrellisScratch::new();
        for n_vals in [32usize, 64, 96, 160, 224] {
            let tgts: Vec<f32> = (0..n_vals)
                .map(|_| code.centre() + rng.next_normal_f32() / code.default_unit())
                .collect();
            let wgts = vec![1.0_f32; n_vals / 4];
            let rw = oxil_models::fitq::row_words(n_vals, code)?;
            let mut words = vec![0u32; rw];
            encode_ring(
                &tgts,
                &wgts,
                code,
                FitqEffort::Fast,
                &mut scratch,
                &mut words,
            )?;
            assert!(
                check_ring_pad_bits(&words, n_vals, code)?,
                "{}: non-zero pad bits for n_vals={n_vals}",
                code.as_str()
            );
        }
    }
    Ok(())
}

#[test]
fn streaming_fitq_writer_passes_strict_open_and_zero_row_checks() -> Result<(), Box<dyn Error>> {
    let dir = temp_test_dir("fitq_container")?;
    let cfg_path = dir.join("config.json");
    fs::write(&cfg_path, b"{\"model_type\":\"oxil_test\"}\n")?;
    let fitq_path = dir.join("model.fitq");

    let mut rng = SplitMix::new(0x51A1_0003);
    let backend = CpuTrellisBackend::default();

    // Matrix with an explicit all-zero row (row 0) to verify §11.1 zero-row handling!
    let mut w_packed: Vec<f32> = (0..128 * 128)
        .map(|_| rng.next_normal_f32() * 0.05)
        .collect();
    w_packed[..128].fill(0.0);
    let (sin_f, sin_w) = generate_signs(128, 100, "L0.in")?;
    let (sout_f, _) = generate_signs(128, 100, "L0.out")?;
    let enc_packed = encode_packed_matrix(
        &w_packed,
        128,
        128,
        TrellisCode::T4,
        128,
        128,
        Some(&sin_f),
        Some(&sout_f),
        FitqEffort::Fast,
        &backend,
    )?;

    // Plain8 with zero row 0 (must reconstruct 0.0 bit-exact with rot_out = 1, rot_in = 128).
    let mut w_plain8: Vec<f32> = (0..32 * 128)
        .map(|_| rng.next_normal_f32() * 0.05)
        .collect();
    w_plain8[..128].fill(0.0);
    let enc_plain8 = encode_plain8_matrix(&w_plain8, 32, 128, Some(&sin_f), 128, None, 1)?;
    assert_eq!(enc_plain8.scales_f16[0], FITQ_MIN_SCALE_F16);

    // Int8Row embedding table with zero row 0.
    let mut w_emb: Vec<f32> = (0..16 * 64).map(|_| rng.next_normal_f32() * 0.05).collect();
    w_emb[..64].fill(0.0);
    let enc_emb = encode_u8_rows(&w_emb, 16, 64)?;
    assert!(enc_emb.sqnr_db > 40.0);

    // PackedRow table with non-256 tail width (`cols = 288 = 256 + 32`) testing pad-bit check!
    let w_prow: Vec<f32> = (0..8 * 288).map(|_| rng.next_normal_f32() * 0.04).collect();
    let enc_prow = encode_packedrow_table(&w_prow, 8, 288, TrellisCode::T3p5, FitqEffort::Fast)?;
    assert!(enc_prow.sqnr_db > 18.0);

    let names = FitqNames {
        embedding: "embed.weight".into(),
        experts: "mlp.experts".into(),
        head: "lm_head.weight".into(),
        layers: "layers.".into(),
    };
    let mut builder = FitqWriterBuilder::new(names);
    builder.add_source_file(&dir, "config.json")?;
    builder.declare_tensor(
        "L0.in",
        0,
        "signs",
        vec![128],
        FitqTensorKind::Signs { n: 128, block: 128 },
    )?;
    builder.declare_tensor(
        "layers.0.proj.weight",
        0,
        "linear",
        vec![128, 128],
        FitqTensorKind::Packed {
            code: TrellisCode::T4,
            effort: FitqEffort::Fast.as_str().into(),
            unit: enc_packed.unit,
            rot_in: 128,
            rot_out: 128,
            sign_in: Some("L0.in".into()),
        },
    )?;
    builder.declare_tensor(
        "lm_head.weight",
        -1,
        "head",
        vec![32, 128],
        FitqTensorKind::Plain8 {
            rot_in: 128,
            rot_out: 1,
            sign_in: Some("L0.in".into()),
        },
    )?;
    builder.declare_tensor(
        "embed.weight",
        -1,
        "embedding",
        vec![16, 64],
        FitqTensorKind::Int8Row,
    )?;
    builder.declare_tensor(
        "layers.0.ple.weight",
        0,
        "table",
        vec![8, 288],
        FitqTensorKind::PackedRow {
            code: TrellisCode::T3p5,
            effort: FitqEffort::Fast.as_str().into(),
            unit: enc_prow.unit,
        },
    )?;
    builder.declare_tensor(
        "layers.0.norm.weight",
        0,
        "norm",
        vec![16],
        FitqTensorKind::Exact {
            dtype: FitqExactDType::F32,
        },
    )?;

    let mut sw = builder.begin_stream(&fitq_path)?;
    // Write deliberately out of lexicographical order to verify pwrite streaming!
    let norm_bytes: Vec<u8> = (0..16).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
    sw.write_tensor_parts(
        "layers.0.norm.weight",
        &BTreeMap::from([("data", norm_bytes.as_slice())]),
    )?;

    let sin_bytes: Vec<u8> = sin_w.iter().flat_map(|w| w.to_le_bytes()).collect();
    sw.write_tensor_parts("L0.in", &BTreeMap::from([("bits", sin_bytes.as_slice())]))?;

    let packed_streams: Vec<u8> = enc_packed
        .streams
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let packed_scales: Vec<u8> = enc_packed
        .s_row_f16
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let packed_osign: Vec<u8> = enc_packed
        .out_signs
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    sw.write_tensor_parts(
        "layers.0.proj.weight",
        &BTreeMap::from([
            ("out_signs", packed_osign.as_slice()),
            ("s_row", packed_scales.as_slice()),
            ("streams", packed_streams.as_slice()),
        ]),
    )?;

    let plain8_scales: Vec<u8> = enc_plain8
        .scales_f16
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    sw.write_tensor_parts(
        "lm_head.weight",
        &BTreeMap::from([
            ("s_row", plain8_scales.as_slice()),
            ("u8", enc_plain8.u8_data.as_slice()),
        ]),
    )?;

    let emb_sc: Vec<u8> = enc_emb
        .scales_f16
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    sw.write_tensor_parts(
        "embed.weight",
        &BTreeMap::from([
            ("scale", emb_sc.as_slice()),
            ("u8", enc_emb.u8_data.as_slice()),
        ]),
    )?;

    let prow_streams: Vec<u8> = enc_prow
        .streams
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let prow_scales: Vec<u8> = enc_prow
        .scale_f16
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    sw.write_tensor_parts(
        "layers.0.ple.weight",
        &BTreeMap::from([
            ("scale", prow_scales.as_slice()),
            ("streams", prow_streams.as_slice()),
        ]),
    )?;

    let final_path = sw.finish()?;
    let opened = FitqFile::open(&final_path, true)?;
    assert_eq!(opened.header().tensors.len(), 6);
    assert!(opened.header().source_files.contains_key("config.json"));

    // Verify decoded `packed` tensor SQNR in original basis matches encoder SQNR!
    let DecodedFitqTensor::Matrix { orig, .. } =
        opened.decode_tensor_cpu("layers.0.proj.weight")?
    else {
        return Err("expected Matrix for layers.0.proj.weight".into());
    };
    let mut sp = 0.0_f64;
    let mut ep = 0.0_f64;
    for (&a, &b) in w_packed.iter().zip(orig.iter()) {
        sp += f64::from(a) * f64::from(a);
        let d = f64::from(a) - f64::from(b);
        ep += d * d;
    }
    let decoded_sqnr = 10.0 * (sp / ep).log10();
    assert!(
        (decoded_sqnr - enc_packed.sqnr_db).abs() < 0.05,
        "decoded original-basis SQNR {decoded_sqnr:.2} != encoder {0:.2}",
        enc_packed.sqnr_db
    );

    // Verify `plain8` zero row decoded to exact 0.0!
    let DecodedFitqTensor::Matrix { orig: p8_orig, .. } =
        opened.decode_tensor_cpu("lm_head.weight")?
    else {
        return Err("expected Matrix for lm_head.weight".into());
    };
    assert!(p8_orig[..128].iter().all(|&v| v == 0.0));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn oqh_v2_shard_writer_roundtrips_with_oqh_decoder() -> Result<(), Box<dyn Error>> {
    let dir = temp_test_dir("oqh_v2")?;
    let mut rng = SplitMix::new(0x51A1_0004);
    let backend = CpuTrellisBackend::default();
    let (rows, cols) = (128usize, 256usize);
    let weights: Vec<f32> = (0..rows * cols)
        .map(|_| rng.next_normal_f32() * 0.04)
        .collect();
    let (sin_f, sin_w) = generate_signs(cols, 55, "oqh.in")?;
    let (sout_f, sout_w) = generate_signs(rows, 55, "oqh.out")?;
    let enc = encode_packed_matrix(
        &weights,
        rows,
        cols,
        TrellisCode::T2p5,
        256,
        128,
        Some(&sin_f),
        Some(&sout_f),
        FitqEffort::Fast,
        &backend,
    )?;

    let mut writer = OqhV2ShardWriter::new(&dir, 64 * 1024 * 1024)?;
    // Push an unaligned 4-byte scalar BEFORE trellis tensors to verify 16B-multiple ordering.
    writer.push_raw(
        "model.scalar_probe",
        "F32",
        vec![1],
        1.25_f32.to_le_bytes().to_vec(),
    )?;
    assert!(
        writer
            .push_raw(
                "model.scalar_probe",
                "F32",
                vec![1],
                1.25_f32.to_le_bytes().to_vec(),
            )
            .is_err(),
        "duplicate tensor name must be rejected"
    );
    writer.push_oqh_dense_2d(
        "model.layers.0.proj",
        TrellisCode::T2p5,
        rows,
        cols,
        256,
        &sin_w,
        &enc,
    )?;
    let (n_shards, total_bytes, omlx_oqh) = writer.finish()?;
    assert_eq!(n_shards, 1);
    assert!(total_bytes > 0);

    let cfg_root = serde_json::json!({ "omlx_oqh": omlx_oqh });
    let parsed = OqhConfig::parse_from_root(&cfg_root)?.ok_or("missing omlx_oqh config block")?;
    assert_eq!(
        parsed.resolve("model.layers.0.proj"),
        Some(TrellisCode::T2p5)
    );

    // Read the written `.safetensors` file back from disk via `SafetensorsMmap::open`!
    let mmap = SafetensorsMmap::open(&dir.join("model.safetensors"))?;
    let w_key = "model.layers.0.proj.tq_words";
    let r_key = "model.layers.0.proj.tq_rscale";
    let i_key = "model.layers.0.proj.tq_isign";
    let o_key = "model.layers.0.proj.tq_osign";
    let s_key = "model.scalar_probe";

    let mut spans = Vec::new();
    for k in [w_key, r_key, i_key, o_key, s_key] {
        let m = mmap.meta(k).ok_or_else(|| format!("missing tensor {k}"))?;
        if k != s_key {
            assert_eq!(
                m.file_start % 16,
                0,
                "trellis tensor {k} start {} not 16B-aligned",
                m.file_start
            );
        }
        spans.push((m.file_start, m.file_end));
    }
    spans.sort_unstable();
    for win in spans.windows(2) {
        assert_eq!(
            win[0].1, win[1].0,
            "non-contiguous gap between tensors in safetensors shard"
        );
    }
    assert_eq!(
        mmap.tensor_bytes(s_key)?,
        &1.25_f32.to_le_bytes(),
        "scalar probe bytes mismatch"
    );

    let spec = deduce_oqh_v2_spec(
        "model.layers.0.proj",
        &mmap.meta(w_key).ok_or("missing w")?.shape,
        &mmap.meta(r_key).ok_or("missing r")?.shape,
        &mmap.meta(i_key).ok_or("missing i")?.shape,
        &mmap.meta(o_key).ok_or("missing o")?.shape,
        parsed.resolve("model.layers.0.proj"),
    )?;
    assert_eq!(spec.code, TrellisCode::T2p5);
    assert_eq!(spec.rot_in, 256);
    assert_eq!(spec.rot_out, 128);

    let read_words_u32 = |b: &[u8]| -> Vec<u32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    };
    let read_scales_f32 = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    };
    let disk_words = read_words_u32(mmap.tensor_bytes(w_key)?);
    let disk_rscale = read_scales_f32(mmap.tensor_bytes(r_key)?);
    let disk_in_signs = read_words_u32(mmap.tensor_bytes(i_key)?);
    let disk_out_signs = read_words_u32(mmap.tensor_bytes(o_key)?);
    assert_eq!(disk_in_signs, sin_w);
    assert_eq!(disk_out_signs, sout_w);

    let decoded = dequantize_oqh_v2_dense_cpu(
        &disk_words,
        &disk_rscale,
        &disk_in_signs,
        &disk_out_signs,
        spec.code,
        rows,
        cols,
        usize::from(spec.rot_in),
        usize::from(spec.rot_out),
    )?;
    let mut sp = 0.0_f64;
    let mut ep = 0.0_f64;
    for (&a, &b) in weights.iter().zip(decoded.iter()) {
        sp += f64::from(a) * f64::from(a);
        let d = f64::from(a) - f64::from(b);
        ep += d * d;
    }
    let sqnr = 10.0 * (sp / ep).log10();
    assert!(
        (sqnr - enc.sqnr_db).abs() < 0.05,
        "oQh v2 decoded SQNR {sqnr:.2} != encoder {:.2}",
        enc.sqnr_db
    );
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn metal_gpu_trellis_backend_matches_sota_sqnr_across_all_seven_codes() -> Result<(), Box<dyn Error>>
{
    let mut rng = SplitMix::new(0x51A1_0007);
    let weights: Vec<f32> = (0..128 * 128)
        .map(|_| rng.next_normal_f32() * 0.03)
        .collect();
    let (sin_f, _) = generate_signs(128, 88, "gpu.in")?;
    let (sout_f, _) = generate_signs(128, 88, "gpu.out")?;
    let gpu = MetalTrellisBackend;
    for (code, floor_db) in [
        (TrellisCode::T2, 10.6_f64),
        (TrellisCode::T2p5, 13.4),
        (TrellisCode::T3, 16.0),
        (TrellisCode::T3p5, 19.3),
        (TrellisCode::T4, 22.6),
        (TrellisCode::T5, 28.5),
        (TrellisCode::T6, 34.0),
    ] {
        let enc = encode_packed_matrix(
            &weights,
            128,
            128,
            code,
            128,
            128,
            Some(&sin_f),
            Some(&sout_f),
            FitqEffort::Standard,
            &gpu,
        )?;
        assert!(
            enc.sqnr_db >= floor_db,
            "Metal {}: {:.2} dB",
            code.as_str(),
            enc.sqnr_db
        );
        assert!(
            enc.s_row_f16
                .iter()
                .all(|&b| f16_is_finite(b) && !f16_is_zero(b))
        );
    }
    let mut w_edge = [[f32::from_bits(1); 64]; 1];
    w_edge[0][0] = -0.0_f32;
    let mut out_edge = vec![0u32; TrellisCode::T2.tile_words()];
    gpu.encode_tiles_batch(
        &[[TrellisCode::T2.centre(); 256]],
        &w_edge,
        TrellisCode::T2,
        FitqEffort::High,
        &mut out_edge,
    )?;
    Ok(())
}
