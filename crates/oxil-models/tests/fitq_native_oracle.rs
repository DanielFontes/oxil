#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

//! Golden CPU-oracle parity, edge-case guard, and `model.visual.*` `int8row` ViT tests for
//! OXIL's native single-file FITQ v1.0 loader (`FitqWeightSource`, `MmapFitqTable`, `WeightStore`).

mod fitq_oracle_common;

use std::fs;
use std::path::Path;

use oxil_backend::{ComputeBackend, TensorShape, TokenId, require_metal_backend};
use oxil_models::fitq::{
    DecodedFitqTensor, FitqFile, FitqWeightSource, TrellisCode, gather_sharded_fitq_rows,
};
use oxil_models::{
    ModelConfig, ModelError, QuantizationMap, QuantizedRowCache, Qwen4LoadOptions, Qwen4MoeModel,
    Qwen4VisionTower, ResolvedPleBacking, ResolvedVisionMode, VisionConfig, WeightStore,
    split_fitq_file_path,
};

use fitq_oracle_common::{
    MiniFitq, Rng, TempDir, build_root_bare_ple_fixture, cpu_matmul_nt, default_names,
    f32_to_f16_bits, rel_l2_and_max,
};

#[test]
fn fitq_gpu_vs_cpu_oracle_all_kinds_and_mixed_moe() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let dir = TempDir::new("cpu_oracle")?;
    let path = dir.path().join("model.fitq");
    let mut rng = Rng::new(0x0A4C_1E01);
    let mut fb = MiniFitq::new();

    fb.push_signs("S64", 64, 64, &mut rng);
    fb.push_signs("S32", 32, 32, &mut rng);
    fb.push_packed(
        "p_unrot.weight",
        TrellisCode::T4,
        32,
        64,
        1,
        1,
        None,
        0,
        "q",
        &mut rng,
    );
    fb.push_packed(
        "p_rot.weight",
        TrellisCode::T3,
        64,
        64,
        64,
        32,
        Some("S64"),
        0,
        "k",
        &mut rng,
    );
    fb.push_packed(
        "p_rin.weight",
        TrellisCode::T2p5,
        32,
        64,
        64,
        1,
        Some("S64"),
        0,
        "v",
        &mut rng,
    );
    fb.push_plain8("pl8_unrot.weight", 32, 64, 1, 1, None, 0, "o", &mut rng);
    fb.push_plain8(
        "pl8_rot.weight",
        64,
        64,
        64,
        32,
        Some("S64"),
        0,
        "head",
        &mut rng,
    );
    fb.push_plain8(
        "pl8_head.weight",
        48,
        64,
        64,
        1,
        Some("S64"),
        -1,
        "head",
        &mut rng,
    );
    // Odd non-16-multiple `int8row` used BOTH as embedding AND as linear (`model.visual.*` path).
    fb.push_int8row("vit_int8.weight", 42, 38, -1, "other", &mut rng);
    // `packedrow` with non-256 tail ring (`cols = 96 = 3 * 32`).
    fb.push_packedrow(
        "pr_emb.weight",
        TrellisCode::T3p5,
        TrellisCode::T3p5.default_unit(),
        24,
        96,
        -1,
        "embed",
        &mut rng,
    )?;

    let mix = [
        TrellisCode::T2,
        TrellisCode::T3,
        TrellisCode::T4,
        TrellisCode::T6,
    ];
    for (e, &code) in mix.iter().enumerate() {
        fb.push_packed(
            &format!("experts.{e}.gate_up"),
            code,
            64,
            64,
            64,
            32,
            Some("S64"),
            0,
            "mlp_gate_up",
            &mut rng,
        );
        fb.push_packed(
            &format!("experts.{e}.down"),
            code,
            64,
            32,
            32,
            16,
            Some("S32"),
            0,
            "mlp_down",
            &mut rng,
        );
    }
    fb.write_to(&path, &default_names())?;

    let cpu_file = FitqFile::open(&path, true)?;
    let mut store = WeightStore::open(&path)?;
    let qm = QuantizationMap::default();

    // 1. All linear kinds tested at BOTH QMV (`M=3`) and GEMM (`M=18`) against `decode_tensor_cpu`.
    let linear_cases = [
        ("p_unrot", "p_unrot.weight", 32usize, 64usize),
        ("p_rot", "p_rot.weight", 64, 64),
        ("p_rin", "p_rin.weight", 32, 64),
        ("pl8_unrot", "pl8_unrot.weight", 32, 64),
        ("pl8_rot", "pl8_rot.weight", 64, 64),
        ("pl8_head", "pl8_head.weight", 48, 64),
        ("vit_int8", "vit_int8.weight", 42, 38),
    ];
    for (prefix, key, n, k) in linear_cases {
        assert!(store.has_linear(prefix));
        let lin = store.take_linear(prefix, &qm)?;
        let w_cpu = match cpu_file.decode_tensor_cpu(key)? {
            DecodedFitqTensor::Matrix { orig, .. } => orig,
            DecodedFitqTensor::Table { values, .. } => values,
            _ => return Err("unexpected decoded kind".into()),
        };
        for m in [3usize, 18usize] {
            let x_vals: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 0.5).collect();
            let x_f32 = backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![m, k]))?;
            let x_bf16 = backend.cast_bf16(&x_f32)?;
            let y_gpu = lin.forward(&backend, &x_bf16)?.to_vec_f32()?;
            let y_ref = cpu_matmul_nt(&x_bf16.to_vec_f32()?, &w_cpu, m, n, k);
            let (rel, max_d) = rel_l2_and_max(&y_gpu, &y_ref);
            assert!(
                rel < 1.2e-2 && max_d < 5e-2,
                "{prefix} (M={m}) drifted vs CPU oracle: rel={rel} max={max_d}"
            );
        }
    }

    // 2. `int8row` and `packedrow` embeddings match `decode_tensor_cpu` tightly.
    for (prefix, key, cols) in [
        ("vit_int8", "vit_int8.weight", 38usize),
        ("pr_emb", "pr_emb.weight", 96),
    ] {
        let emb = store.take_embedding(prefix, &qm)?;
        let DecodedFitqTensor::Table { values, .. } = cpu_file.decode_tensor_cpu(key)? else {
            return Err("expected Table".into());
        };
        let ids = [0i32, 3, 7, 15];
        let idx_t = backend.tensor_from_i32(&ids, &TensorShape::new(vec![ids.len()]))?;
        let gpu = emb.forward(&backend, &idx_t)?.to_vec_f32()?;
        let mut cpu_rows = Vec::with_capacity(ids.len() * cols);
        for &id in &ids {
            let r = id as usize;
            cpu_rows.extend_from_slice(&values[r * cols..(r + 1) * cols]);
        }
        let (rel, max_d) = rel_l2_and_max(&gpu, &cpu_rows);
        assert!(
            rel < 5e-3 && max_d < 5e-3,
            "embedding {prefix}: rel={rel} max={max_d}"
        );
    }

    // 3. Heterogeneous mixed-code MoE `gate_up` matches per-expert CPU oracle matmul.
    let (gate_up, _) = store.take_fitq_routed_experts("experts", 4)?;
    let x_vals: Vec<f32> = (0..2 * 64).map(|_| rng.next_f32() * 0.5).collect();
    let x_t =
        backend.cast_bf16(&backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![1, 2, 64]))?)?;
    let idx_vals = [0i32, 3, 1, 2];
    let idx_t = backend.tensor_from_i32(&idx_vals, &TensorShape::new(vec![1, 2, 2]))?;
    let (sorted_x, sorted_idx, _inv) = backend.moe_sort_tokens_with_inv(&x_t, &idx_t)?;
    let sorted_x_vec = sorted_x.to_vec_f32()?;
    let sorted_idx_vec = sorted_idx.to_vec_i64()?;
    let y_gpu = gate_up
        .forward(&backend, &sorted_x, &sorted_idx, true)?
        .to_vec_f32()?;
    for (slot, &e_i64) in sorted_idx_vec.iter().enumerate() {
        let e = usize::try_from(e_i64)?;
        let DecodedFitqTensor::Matrix { orig, .. } =
            cpu_file.decode_tensor_cpu(&format!("experts.{e}.gate_up"))?
        else {
            return Err("expected Matrix".into());
        };
        let ref_row = cpu_matmul_nt(&sorted_x_vec[slot * 64..(slot + 1) * 64], &orig, 1, 64, 64);
        let off = slot * 64;
        let (rel, max_d) = rel_l2_and_max(&y_gpu[off..off + 64], &ref_row);
        assert!(
            rel < 1.2e-2 && max_d < 5e-2,
            "mixed MoE slot={slot} e={e}: rel={rel} max={max_d}"
        );
    }
    Ok(())
}

#[test]
fn fitq_mmap_table_heterogeneous_duplicates_lru_bypass_and_bad_scale()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let dir = TempDir::new("mmap_edges")?;
    let path = dir.path().join("model.fitq");
    let mut rng = Rng::new(0x0A4C_1E02);
    let mut fb = MiniFitq::new();

    fb.push_int8row("t0.weight", 16, 64, 0, "ple", &mut rng);
    fb.push_packedrow(
        "t1.weight",
        TrellisCode::T4,
        0.25,
        16,
        64,
        0,
        "ple",
        &mut rng,
    )?;
    fb.push_packedrow(
        "t2.weight",
        TrellisCode::T4,
        0.75,
        16,
        64,
        0,
        "ple",
        &mut rng,
    )?;
    fb.push_packedrow(
        "t3.weight",
        TrellisCode::T3,
        0.40,
        16,
        64,
        0,
        "ple",
        &mut rng,
    )?;
    fb.write_to(&path, &default_names())?;

    let cpu_file = FitqFile::open(&path, true)?;
    let mut tables = Vec::new();
    {
        // Drop `WeightStore` immediately to prove `PreadFile` outlives the load-time mmap!
        let mut store = WeightStore::open(&path)?;
        for name in ["t0", "t1", "t2", "t3"] {
            tables.push(store.open_mmap_fitq_table(name)?);
        }
    }

    let mut cpu_tables = Vec::new();
    for key in ["t0.weight", "t1.weight", "t2.weight", "t3.weight"] {
        let DecodedFitqTensor::Table { values, .. } = cpu_file.decode_tensor_cpu(key)? else {
            return Err("expected Table".into());
        };
        cpu_tables.push(values);
    }

    let lookups = [
        (0, 2),
        (1, 5),
        (2, 5),
        (3, 1),
        (0, 2),
        (2, 5),
        (1, 9),
        (3, 11),
        (0, 14),
        (2, 15),
    ];
    let max_row_b = tables
        .iter()
        .map(oxil_models::MmapFitqTable::packed_row_bytes)
        .max()
        .unwrap_or(64);
    let mut tiny_cache = QuantizedRowCache::new(max_row_b * 3, max_row_b);
    let cold = gather_sharded_fitq_rows(&backend, &tables, &lookups, Some(&mut tiny_cache))?
        .to_vec_f32()?;
    let warm = gather_sharded_fitq_rows(&backend, &tables, &lookups, Some(&mut tiny_cache))?
        .to_vec_f32()?;
    let uncached = gather_sharded_fitq_rows(&backend, &tables, &lookups, None)?.to_vec_f32()?;
    assert_eq!(cold, warm);
    assert_eq!(cold, uncached);
    assert!(tiny_cache.stats().evictions > 0);

    for (slot, &(tid, rid)) in lookups.iter().enumerate() {
        let (rel, max_d) = rel_l2_and_max(
            &cold[slot * 64..(slot + 1) * 64],
            &cpu_tables[tid][rid * 64..(rid + 1) * 64],
        );
        assert!(
            rel < 5e-3 && max_d < 5e-3,
            "slot {slot} (t={tid}, r={rid}): rel={rel} max={max_d}"
        );
    }

    // Table index > u16::MAX bypasses LRU cleanly without truncating table_id.
    let hi_tid = usize::from(u16::MAX) + 1;
    let mut many_tables = vec![tables[0].clone(); hi_tid];
    many_tables.push(tables[1].clone());
    let mut big_cache = QuantizedRowCache::new(1024 * 1024, max_row_b);
    let hi_out = gather_sharded_fitq_rows(
        &backend,
        &many_tables,
        &[(0, 3), (hi_tid, 3)],
        Some(&mut big_cache),
    )?
    .to_vec_f32()?;
    assert!(rel_l2_and_max(&hi_out[..64], &cpu_tables[0][3 * 64..4 * 64]).1 < 5e-3);
    assert!(rel_l2_and_max(&hi_out[64..128], &cpu_tables[1][3 * 64..4 * 64]).1 < 5e-3);

    // Lazy open must still reject 0.0 and NaN f16 scales when read via embedding/linear/mmap.
    let bad_path = dir.path().join("bad_scales.fitq");
    let mut bad = MiniFitq::new();
    let mut z_sc = vec![f32_to_f16_bits(0.1); 4];
    z_sc[2] = 0x0000;
    bad.push_int8row_with_scales("zero_s.weight", 4, 32, &z_sc, 0, "ple", &mut rng);
    let mut n_sc = vec![f32_to_f16_bits(0.1); 4];
    n_sc[1] = 0x7E00;
    bad.push_int8row_with_scales("nan_s.weight", 4, 32, &n_sc, 0, "ple", &mut rng);
    bad.write_to(&bad_path, &default_names())?;

    let src = FitqWeightSource::open(&bad_path, backend.clone(), false)?;
    assert!(matches!(
        src.take_embedding("zero_s"),
        Err(ModelError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        src.take_linear("nan_s"),
        Err(ModelError::UnsupportedFormat(_))
    ));
    let tbl_zero = src.open_mmap_table("zero_s")?;
    let tbl_nan = src.open_mmap_table("nan_s")?;
    assert!(matches!(
        gather_sharded_fitq_rows(&backend, &[tbl_zero], &[(0, 2)], None),
        Err(ModelError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        gather_sharded_fitq_rows(&backend, &[tbl_nan], &[(0, 1)], None),
        Err(ModelError::UnsupportedFormat(_))
    ));
    Ok(())
}

#[test]
fn fitq_exact_dtypes_u64_precision_and_guards() -> Result<(), Box<dyn std::error::Error>> {
    let _backend = require_metal_backend!();
    let dir = TempDir::new("exact_guards")?;
    let path = dir.path().join("model.fitq");
    let mut rng = Rng::new(0x0A4C_1E03);
    let mut fb = MiniFitq::new();

    // U64 > 2^24 (`23_703_573_157_769`, Qwen4 PLE prime) must stay bit-exact!
    let big_u64: u64 = 23_703_573_157_769;
    fb.push_exact_raw(
        "u64_t",
        "U64",
        &[2],
        [42u64, big_u64]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect(),
        -1,
        "other",
    );
    fb.push_exact_raw(
        "i64_t",
        "I64",
        &[2],
        [-7i64, 9_007_199_254_740_993i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect(),
        -1,
        "other",
    );
    fb.push_exact_raw(
        "i32_t",
        "I32",
        &[2],
        [-12i32, 345i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect(),
        -1,
        "other",
    );
    fb.push_exact_raw(
        "u32_t",
        "U32",
        &[2],
        [1u32, 99u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
        -1,
        "other",
    );
    fb.push_exact_raw("u8_t", "U8", &[3], vec![0u8, 128, 255], -1, "other");
    fb.push_exact_raw(
        "f32_t",
        "F32",
        &[2],
        [1.25f32, -2.5f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        -1,
        "other",
    );
    fb.push_exact_raw(
        "f16_t",
        "F16",
        &[2],
        [f32_to_f16_bits(0.5), f32_to_f16_bits(-1.5)]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect(),
        -1,
        "other",
    );
    fb.push_exact_bf16("bf16_t", &[2], &[0.25, -0.75], -1, "other");
    fb.push_exact_raw("bool_t", "BOOL", &[2], vec![0u8, 1u8], -1, "other");
    fb.push_exact_raw("f8e4_t", "F8_E4M3", &[2], vec![0x38u8, 0xB8u8], -1, "other");
    fb.push_exact_raw("f8e5_t", "F8_E5M2", &[2], vec![0x3Cu8, 0xBCu8], -1, "other");
    fb.push_signs("S_BAD8", 32, 8, &mut rng);
    fb.push_packed(
        "bad_rin.weight",
        TrellisCode::T4,
        32,
        32,
        8,
        1,
        Some("S_BAD8"),
        0,
        "q",
        &mut rng,
    );
    fb.push_plain8("bad_rout.weight", 256, 32, 1, 256, None, 0, "q", &mut rng);
    fb.write_to(&path, &default_names())?;

    let mut store = WeightStore::open(&path)?;
    assert_eq!(
        store.take_tensor("u64_t")?.to_vec_i64()?,
        vec![42, big_u64.cast_signed()]
    );
    assert_eq!(
        store.take_tensor("i64_t")?.to_vec_i64()?,
        vec![-7, 9_007_199_254_740_993]
    );
    assert_eq!(store.take_tensor("i32_t")?.to_vec_i64()?, vec![-12, 345]);
    assert_eq!(store.take_tensor("f32_t")?.to_vec_f32()?, vec![1.25, -2.5]);
    assert_eq!(store.take_tensor("f16_t")?.to_vec_f32()?, vec![0.5, -1.5]);
    assert_eq!(
        store.take_tensor("bf16_t")?.to_vec_f32()?,
        vec![0.25, -0.75]
    );
    assert_eq!(store.take_tensor("bool_t")?.to_vec_f32()?, vec![0.0, 1.0]);
    assert_eq!(store.take_tensor("f8e4_t")?.to_vec_f32()?, vec![1.0, -1.0]);
    assert_eq!(store.take_tensor("f8e5_t")?.to_vec_f32()?, vec![1.0, -1.0]);
    assert_eq!(store.take_tensor("u8_t")?.shape(), vec![3]);
    assert_eq!(store.take_tensor("u32_t")?.shape(), vec![2]);

    let qm = QuantizationMap::default();
    assert!(matches!(
        store.take_linear("bad_rin", &qm),
        Err(ModelError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        store.take_linear("bad_rout", &qm),
        Err(ModelError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        store.take_switch_linear("experts", &qm),
        Err(ModelError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        store.take_switch_linear_dense("experts.w"),
        Err(ModelError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        store.open_mmap_quantized_table("t0", &qm),
        Err(ModelError::UnsupportedFormat(_))
    ));

    let missing = dir.path().join("does_not_exist.fitq");
    let err = WeightStore::open(&missing)
        .err()
        .ok_or("expected missing fitq error")?;
    assert!(
        err.to_string().contains("does_not_exist.fitq"),
        "unexpected error: {err}"
    );
    assert_eq!(
        split_fitq_file_path(Path::new("model.fitq")),
        (Path::new("."), true)
    );

    fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "custom_test"}"#,
    )?;
    let cfg = ModelConfig::from_dir(&dir.path().join(".").join("model.fitq"))?;
    assert_ne!(cfg.model_id, "unknown");
    Ok(())
}

#[test]
#[allow(clippy::float_cmp, reason = "mmap and RAM must agree exactly")]
fn fitq_model_visual_int8row_vit_and_root_layout_and_bare_ple()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let dir = TempDir::new("vit_and_root")?;
    let mut rng = Rng::new(0x0A4C_1E04);

    // Part A: `model.visual.*` ViT with `int8row` linears + `int8row` pos_embed (`aktor-lab` layout).
    let vcfg = VisionConfig {
        depth: 1,
        hidden_size: 32,
        num_heads: 4,
        intermediate_size: 52, // non-16-multiple mirroring real 4304
        in_channels: 3,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        out_hidden_size: 64,
        num_position_embeddings: 16,
        hidden_act: "gelu_pytorch_tanh".to_owned(),
    };
    let mut vfb = MiniFitq::new();
    let pe_w: Vec<f32> = (0..vcfg.hidden_size * vcfg.patch_elements())
        .map(|_| rng.next_f32() * 0.1)
        .collect();
    vfb.push_exact_bf16(
        "model.visual.patch_embed.proj.weight",
        &[32, 3, 2, 4, 4],
        &pe_w,
        -1,
        "other",
    );
    vfb.push_exact_bf16(
        "model.visual.patch_embed.proj.bias",
        &[32],
        &[0.01; 32],
        -1,
        "other",
    );
    vfb.push_int8row(
        "model.visual.pos_embed.weight",
        16,
        32,
        -1,
        "embed",
        &mut rng,
    );

    let blk = "model.visual.blocks.0";
    vfb.push_exact_bf16(&format!("{blk}.norm1.weight"), &[32], &[1.0; 32], 0, "norm");
    vfb.push_exact_bf16(&format!("{blk}.norm1.bias"), &[32], &[0.0; 32], 0, "norm");
    vfb.push_int8row(
        &format!("{blk}.attn.qkv.weight"),
        96,
        32,
        0,
        "qkv",
        &mut rng,
    );
    vfb.push_exact_bf16(
        &format!("{blk}.attn.qkv.bias"),
        &[96],
        &vec![0.0; 96],
        0,
        "other",
    );
    vfb.push_int8row(&format!("{blk}.attn.proj.weight"), 32, 32, 0, "o", &mut rng);
    vfb.push_exact_bf16(
        &format!("{blk}.attn.proj.bias"),
        &[32],
        &[0.0; 32],
        0,
        "other",
    );
    vfb.push_exact_bf16(&format!("{blk}.norm2.weight"), &[32], &[1.0; 32], 0, "norm");
    vfb.push_exact_bf16(&format!("{blk}.norm2.bias"), &[32], &[0.0; 32], 0, "norm");
    vfb.push_int8row(
        &format!("{blk}.mlp.linear_fc1.weight"),
        52,
        32,
        0,
        "other",
        &mut rng,
    );
    vfb.push_exact_bf16(
        &format!("{blk}.mlp.linear_fc1.bias"),
        &[52],
        &vec![0.0; 52],
        0,
        "other",
    );
    vfb.push_int8row(
        &format!("{blk}.mlp.linear_fc2.weight"),
        32,
        52,
        0,
        "other",
        &mut rng,
    );
    vfb.push_exact_bf16(
        &format!("{blk}.mlp.linear_fc2.bias"),
        &[32],
        &[0.0; 32],
        0,
        "other",
    );
    vfb.push_exact_bf16(
        "model.visual.merger.norm.weight",
        &[32],
        &[1.0; 32],
        -1,
        "norm",
    );
    vfb.push_exact_bf16(
        "model.visual.merger.norm.bias",
        &[32],
        &[0.0; 32],
        -1,
        "norm",
    );
    vfb.push_int8row(
        "model.visual.merger.linear_fc1.weight",
        128,
        128,
        -1,
        "other",
        &mut rng,
    );
    vfb.push_exact_bf16(
        "model.visual.merger.linear_fc1.bias",
        &[128],
        &vec![0.0; 128],
        -1,
        "other",
    );
    vfb.push_int8row(
        "model.visual.merger.linear_fc2.weight",
        64,
        128,
        -1,
        "other",
        &mut rng,
    );
    vfb.push_exact_bf16(
        "model.visual.merger.linear_fc2.bias",
        &[64],
        &vec![0.0; 64],
        -1,
        "other",
    );

    let vit_path = dir.path().join("vit.fitq");
    vfb.write_to(&vit_path, &default_names())?;
    let mut vstore = WeightStore::open(&vit_path)?;
    let vit = Qwen4VisionTower::load_optional(&backend, &mut vstore, Some(&vcfg))?
        .ok_or("expected model.visual.* ViT to load")?;
    let patches: Vec<f32> = (0..16 * vcfg.patch_elements())
        .map(|_| rng.next_f32() * 0.25)
        .collect();
    let vis_out = vit.encode_patches(&backend, &patches, [1, 4, 4])?;
    assert_eq!(vis_out.shape(), vec![4, 64]);
    let vis_vals = vis_out.to_vec_f32()?;
    assert!(vis_vals.iter().all(|v| v.is_finite()) && vis_vals.iter().any(|v| v.abs() > 1e-4));

    // Part B: Root-level `meta.names` (`layers.`, `embed_tokens.weight`) + bare PLE shard (no `.weight`).
    let root_dir = TempDir::new("root_bare_ple")?;
    build_root_bare_ple_fixture(root_dir.path(), &mut rng)?;

    let opts_mmap = Qwen4LoadOptions {
        ple_backing: ResolvedPleBacking::Mmap,
        ple_row_cache_bytes: 64 * 1024,
        vision_mode: ResolvedVisionMode::Off,
    };
    let opts_ram = Qwen4LoadOptions {
        ple_backing: ResolvedPleBacking::Ram,
        ple_row_cache_bytes: 0,
        vision_mode: ResolvedVisionMode::Off,
    };
    let m_mmap = Qwen4MoeModel::load_with_options(root_dir.path(), opts_mmap)?;
    let m_ram = Qwen4MoeModel::load_with_options(root_dir.path(), opts_ram)?;
    let mut c1 = m_mmap.new_cache();
    let mut c2 = m_ram.new_cache();
    let toks = [TokenId(1), TokenId(2), TokenId(3)];
    let out1 = m_mmap.forward(&backend, &toks, &mut c1)?.to_vec_f32()?;
    let out2 = m_ram.forward(&backend, &toks, &mut c2)?.to_vec_f32()?;
    assert_eq!(
        rel_l2_and_max(&out1, &out2).1,
        0.0,
        "bare-shard root-layout PLE mmap == ram"
    );
    Ok(())
}
