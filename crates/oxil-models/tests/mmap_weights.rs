//! Unit and bit-exact MLX parity tests for `SafetensorsMmap`, `MmapQuantizedTable`,
//! `QuantizedRowCache`, and `gather_sharded_rows`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use oxil_backend::{ComputeBackend, MlxBackend, RawDType, SafetensorsShard, TensorShape};
use oxil_models::{
    EmbeddingWeights, MmapQuantizedTable, ModelConfig, ModelError, QuantizationSpec,
    QuantizedRowCache, SafetensorsMmap, WeightStore, gather_sharded_rows,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(tag: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("oxil_mmap_test_{pid}_{id}_{tag}.safetensors"));
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn build_manual_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
    let hdr = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr);
    out.extend_from_slice(payload);
    out
}

#[test]
fn safetensors_mmap_parses_metadata_and_rejects_corrupt_files() -> Result<(), ModelError> {
    // Valid 2x2 U32 tensor + __metadata__ block.
    let valid_guard = TempFileGuard::new("valid");
    let hdr = r#"{"__metadata__":{"format":"mlx"},"tbl.weight":{"dtype":"U32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let payload: Vec<u8> = [11u32, 22, 33, 44]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    fs::write(valid_guard.path(), build_manual_safetensors(hdr, &payload)).map_err(|source| {
        ModelError::ConfigIo {
            path: valid_guard.path().to_path_buf(),
            source,
        }
    })?;

    let shard = SafetensorsMmap::open(valid_guard.path())?;
    assert!(shard.contains("tbl.weight"));
    assert!(!shard.contains("__metadata__"));
    let view = shard.view_2d("tbl.weight")?;
    assert_eq!(view.num_rows(), 2);
    assert_eq!(view.cols(), 2);
    assert_eq!(view.row_bytes(), 8);
    assert_eq!(view.dtype(), RawDType::U32);
    assert_eq!(view.row_slice(0)?, &payload[0..8]);
    assert_eq!(view.row_slice(1)?, &payload[8..16]);
    assert!(matches!(
        view.row_slice(2),
        Err(ModelError::InvalidShape(_))
    ));

    // Empty file must fail cleanly.
    let empty_guard = TempFileGuard::new("empty");
    fs::write(empty_guard.path(), []).map_err(|source| ModelError::ConfigIo {
        path: empty_guard.path().to_path_buf(),
        source,
    })?;
    assert!(matches!(
        SafetensorsMmap::open(empty_guard.path()),
        Err(ModelError::InvalidShape(_))
    ));

    // Truncated header past EOF must fail cleanly.
    let trunc_guard = TempFileGuard::new("trunc");
    let mut bad = Vec::new();
    bad.extend_from_slice(&999u64.to_le_bytes());
    bad.extend_from_slice(b"{}");
    fs::write(trunc_guard.path(), bad).map_err(|source| ModelError::ConfigIo {
        path: trunc_guard.path().to_path_buf(),
        source,
    })?;
    assert!(matches!(
        SafetensorsMmap::open(trunc_guard.path()),
        Err(ModelError::InvalidShape(_))
    ));

    // Byte size mismatch against shape * dtype must fail cleanly.
    let mismatch_guard = TempFileGuard::new("mismatch");
    let bad_hdr = r#"{"x":{"dtype":"U32","shape":[2,2],"data_offsets":[0,8]}}"#;
    fs::write(
        mismatch_guard.path(),
        build_manual_safetensors(bad_hdr, &[0u8; 8]),
    )
    .map_err(|source| ModelError::ConfigIo {
        path: mismatch_guard.path().to_path_buf(),
        source,
    })?;
    assert!(matches!(
        SafetensorsMmap::open(mismatch_guard.path()),
        Err(ModelError::InvalidShape(_))
    ));

    // Inverted offsets [8, 4] must fail cleanly.
    let inv_guard = TempFileGuard::new("inverted");
    let inv_hdr = r#"{"x":{"dtype":"U8","shape":[1,4],"data_offsets":[8,4]}}"#;
    fs::write(
        inv_guard.path(),
        build_manual_safetensors(inv_hdr, &[0u8; 8]),
    )
    .map_err(|source| ModelError::ConfigIo {
        path: inv_guard.path().to_path_buf(),
        source,
    })?;
    assert!(matches!(
        SafetensorsMmap::open(inv_guard.path()),
        Err(ModelError::InvalidShape(_))
    ));
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn synthetic_matrix(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| {
            let v = ((i.wrapping_mul(37 + seed) + 13 * seed + 7) % 199) as f32;
            (v / 199.0 - 0.5) * 1.75
        })
        .collect()
}

struct SynthTable<'a> {
    prefix: &'a str,
    rows: usize,
    cols: usize,
    bits: i32,
    group_size: i32,
    cast_scales_f16: bool,
    seed: usize,
}

fn write_quantized_table(
    backend: &MlxBackend,
    shard: &mut SafetensorsShard,
    cfg: &SynthTable<'_>,
) -> Result<(), ModelError> {
    let f32_t = backend.tensor_from_f32(
        &synthetic_matrix(cfg.rows, cfg.cols, cfg.seed),
        &TensorShape::new(vec![cfg.rows, cfg.cols]),
    )?;
    let bf16_t = backend.cast_bf16(&f32_t)?;
    let q = backend.quantize_affine(&bf16_t, cfg.group_size, cfg.bits)?;
    let (scales, biases) = if cfg.cast_scales_f16 {
        let f16_ref = backend.zeros_f16(&[1])?;
        (
            backend.cast_like(&q.scales, &f16_ref)?,
            backend.cast_like(&q.biases, &f16_ref)?,
        )
    } else {
        (q.scales, q.biases)
    };
    shard.insert(&format!("{}.weight", cfg.prefix), &q.weight);
    shard.insert(&format!("{}.scales", cfg.prefix), &scales);
    shard.insert(&format!("{}.biases", cfg.prefix), &biases);
    Ok(())
}

#[test]
fn mmap_quantized_table_matches_mlx_bit_exact_across_bitwidths_and_scale_dtypes()
-> Result<(), ModelError> {
    let backend = oxil_backend::require_metal_backend!();
    let guard = TempFileGuard::new("parity_bits");
    let mut writer = SafetensorsShard::new_empty();

    let cases: &[(&str, u8, u16, bool, usize)] = &[
        ("q2_bf16", 2, 64, false, 1),
        ("q3_bf16", 3, 64, false, 2),
        ("q4_bf16", 4, 64, false, 3),
        ("q4_gs32", 4, 32, false, 6),
        ("q4_f16", 4, 64, true, 4),
        ("q6_bf16", 6, 64, false, 7),
        ("q8_bf16", 8, 64, false, 5),
    ];

    for &(prefix, bits, gs, f16_scales, seed) in cases {
        write_quantized_table(
            &backend,
            &mut writer,
            &SynthTable {
                prefix,
                rows: 16,
                cols: 128,
                bits: i32::from(bits),
                group_size: i32::from(gs),
                cast_scales_f16: f16_scales,
                seed,
            },
        )?;
    }
    writer.save(guard.path())?;

    let mmap_shard = SafetensorsMmap::open(guard.path())?;
    let mut ram_shard = SafetensorsShard::load(guard.path())?;
    let query_rows: &[usize] = &[15, 0, 7, 3, 7, 12, 0];
    let query_i32: Vec<i32> = query_rows
        .iter()
        .map(|&r| i32::try_from(r).unwrap_or(0))
        .collect();
    let idx_t = backend.tensor_from_i32(&query_i32, &TensorShape::new(vec![query_i32.len()]))?;

    for &(prefix, bits, group_size, _, _) in cases {
        let spec = QuantizationSpec {
            bits,
            group_size,
            mode: "affine".to_owned(),
        };
        let mmap_table = MmapQuantizedTable::from_shard(&mmap_shard, prefix, &spec)?;
        let mut cache = QuantizedRowCache::new(64 * 1024, mmap_table.packed_row_bytes());

        let mmap_out = mmap_table.gather_rows(&backend, query_rows, Some(&mut cache), 0)?;
        let stats = cache.stats();
        assert_eq!(
            stats.misses, 5,
            "expected 5 unique rows missed (intra-batch duplicates deduplicated) for {prefix}"
        );
        assert_eq!(stats.entries, 5);

        // Second pass over same rows must be 100% cache hits.
        let cached_out = mmap_table.gather_rows(&backend, query_rows, Some(&mut cache), 0)?;
        assert_eq!(cache.stats().misses, 5);
        assert_eq!(cache.stats().hits, query_rows.len() as u64);

        let w = ram_shard.take(&format!("{prefix}.weight"))?;
        let s = backend.cast_bf16(&ram_shard.take(&format!("{prefix}.scales"))?)?;
        let b = backend.cast_bf16(&ram_shard.take(&format!("{prefix}.biases"))?)?;
        let ram_emb = EmbeddingWeights::Quantized {
            weight: w,
            scales: s,
            biases: Some(b),
            bits: i32::from(bits),
            group_size: i32::from(group_size),
            mode: "affine".to_owned(),
        };
        let ram_out = ram_emb.forward(&backend, &idx_t)?;

        assert_eq!(mmap_out.shape(), ram_out.shape());
        assert_eq!(
            mmap_out.to_vec_f32()?,
            ram_out.to_vec_f32()?,
            "bit-exact mismatch for {prefix}"
        );
        assert_eq!(
            cached_out.to_vec_f32()?,
            ram_out.to_vec_f32()?,
            "cache-hit bit-exact mismatch for {prefix}"
        );
    }
    Ok(())
}

#[test]
fn gather_sharded_rows_matches_ram_for_homogeneous_and_mixed_tables() -> Result<(), ModelError> {
    let backend = oxil_backend::require_metal_backend!();
    let guard = TempFileGuard::new("sharded");
    let mut writer = SafetensorsShard::new_empty();
    write_quantized_table(
        &backend,
        &mut writer,
        &SynthTable {
            prefix: "s0",
            rows: 8,
            cols: 128,
            bits: 4,
            group_size: 64,
            cast_scales_f16: false,
            seed: 11,
        },
    )?;
    write_quantized_table(
        &backend,
        &mut writer,
        &SynthTable {
            prefix: "s1",
            rows: 8,
            cols: 128,
            bits: 4,
            group_size: 64,
            cast_scales_f16: false,
            seed: 12,
        },
    )?;
    write_quantized_table(
        &backend,
        &mut writer,
        &SynthTable {
            prefix: "s2",
            rows: 8,
            cols: 128,
            bits: 8,
            group_size: 64,
            cast_scales_f16: false,
            seed: 13,
        },
    )?;
    writer.save(guard.path())?;

    let mmap_shard = SafetensorsMmap::open(guard.path())?;
    let mut ram_shard = SafetensorsShard::load(guard.path())?;
    let spec4 = QuantizationSpec {
        bits: 4,
        group_size: 64,
        mode: "affine".to_owned(),
    };
    let spec8 = QuantizationSpec {
        bits: 8,
        group_size: 64,
        mode: "affine".to_owned(),
    };
    let tables = vec![
        MmapQuantizedTable::from_shard(&mmap_shard, "s0", &spec4)?,
        MmapQuantizedTable::from_shard(&mmap_shard, "s1", &spec4)?,
        MmapQuantizedTable::from_shard(&mmap_shard, "s2", &spec8)?,
    ];
    let mut ram_tables = Vec::new();
    for (prefix, bits) in [("s0", 4), ("s1", 4), ("s2", 8)] {
        ram_tables.push(EmbeddingWeights::Quantized {
            weight: ram_shard.take(&format!("{prefix}.weight"))?,
            scales: backend.cast_bf16(&ram_shard.take(&format!("{prefix}.scales"))?)?,
            biases: Some(backend.cast_bf16(&ram_shard.take(&format!("{prefix}.biases"))?)?),
            bits,
            group_size: 64,
            mode: "affine".to_owned(),
        });
    }

    let max_row_bytes = tables
        .iter()
        .map(MmapQuantizedTable::packed_row_bytes)
        .max()
        .unwrap_or(0);
    let mut cache = QuantizedRowCache::new(64 * 1024, max_row_bytes);

    // 1) Homogeneous fast path (both s0 and s1 are 4-bit).
    let homo_lookups = [(0usize, 3usize), (1, 1), (0, 0), (1, 5), (0, 3)];
    let homo_out = gather_sharded_rows(&backend, &tables, &homo_lookups, Some(&mut cache))?;
    let mut ref_rows = Vec::new();
    for &(tid, row) in &homo_lookups {
        let r_i32 = i32::try_from(row).unwrap_or(0);
        ref_rows.push(ram_tables[tid].forward_single(&backend, r_i32)?);
    }
    let homo_ref = backend.concat_many(&ref_rows, 0)?;
    assert_eq!(homo_out.to_vec_f32()?, homo_ref.to_vec_f32()?);

    // 2) Heterogeneous fallback (mixes 4-bit s0/s1 with 8-bit s2).
    let mixed_lookups = [(0usize, 2usize), (2, 4), (1, 0), (2, 1), (0, 7)];
    let mixed_out = gather_sharded_rows(&backend, &tables, &mixed_lookups, Some(&mut cache))?;
    let mut mixed_ref_rows = Vec::new();
    for &(tid, row) in &mixed_lookups {
        let r_i32 = i32::try_from(row).unwrap_or(0);
        mixed_ref_rows.push(ram_tables[tid].forward_single(&backend, r_i32)?);
    }
    let mixed_ref = backend.concat_many(&mixed_ref_rows, 0)?;
    assert_eq!(mixed_out.to_vec_f32()?, mixed_ref.to_vec_f32()?);

    // 3) Out-of-bounds table index AFTER a layout mismatch must return Err (never panic).
    let oob_lookups = [(0usize, 0usize), (2, 0), (99, 0)];
    let oob_err = gather_sharded_rows(&backend, &tables, &oob_lookups, Some(&mut cache));
    assert!(
        oob_err.is_err(),
        "expected Err on heterogeneous out-of-bounds tid=99"
    );
    Ok(())
}

#[test]
fn parallel_pread_fanout_and_zero_capacity_cache_match_mlx_bit_exact() -> Result<(), ModelError> {
    let backend = oxil_backend::require_metal_backend!();
    let guard = TempFileGuard::new("parallel_pread_24");
    let mut writer = SafetensorsShard::new_empty();
    write_quantized_table(
        &backend,
        &mut writer,
        &SynthTable {
            prefix: "big",
            rows: 32,
            cols: 128,
            bits: 4,
            group_size: 64,
            cast_scales_f16: false,
            seed: 41,
        },
    )?;
    writer.save(guard.path())?;

    let mmap_shard = SafetensorsMmap::open(guard.path())?;
    let mut ram_shard = SafetensorsShard::load(guard.path())?;
    let spec = QuantizationSpec {
        bits: 4,
        group_size: 64,
        mode: "affine".to_owned(),
    };
    let tbl = MmapQuantizedTable::from_shard(&mmap_shard, "big", &spec)?;

    // 24 unique cold misses + duplicates exercises the QD=8 parallel pread `thread::scope` path.
    let mut rows: Vec<usize> = (0..24).rev().collect();
    rows.extend([3usize, 17, 0, 23]);
    let mut zero_cache = QuantizedRowCache::new(0, tbl.packed_row_bytes());
    let out_zero = tbl.gather_rows(&backend, &rows, Some(&mut zero_cache), 0)?;
    assert_eq!(zero_cache.stats().entries, 0);
    assert_eq!(zero_cache.stats().misses, 24);

    let mut live_cache = QuantizedRowCache::new(64 * 1024, tbl.packed_row_bytes());
    let out_live = tbl.gather_rows(&backend, &rows, Some(&mut live_cache), 0)?;
    assert_eq!(live_cache.stats().entries, 24);
    assert_eq!(live_cache.stats().misses, 24);

    let w = ram_shard.take("big.weight")?;
    let s = backend.cast_bf16(&ram_shard.take("big.scales")?)?;
    let b = backend.cast_bf16(&ram_shard.take("big.biases")?)?;
    let ram_emb = EmbeddingWeights::Quantized {
        weight: w,
        scales: s,
        biases: Some(b),
        bits: 4,
        group_size: 64,
        mode: "affine".to_owned(),
    };
    let idx_i32: Vec<i32> = rows
        .iter()
        .map(|&r| i32::try_from(r).unwrap_or(0))
        .collect();
    let idx_t = backend.tensor_from_i32(&idx_i32, &TensorShape::new(vec![idx_i32.len()]))?;
    let expected = ram_emb.forward(&backend, &idx_t)?.to_vec_f32()?;
    assert_eq!(out_zero.to_vec_f32()?, expected);
    assert_eq!(out_live.to_vec_f32()?, expected);
    Ok(())
}

#[test]
fn optional_live_checkpoint_ple_shard0_bit_exact_parity() -> Result<(), ModelError> {
    let Ok(model_dir_str) = std::env::var("OXIL_TEST_MODEL_DIR") else {
        return Ok(());
    };
    let backend = oxil_backend::require_metal_backend!();
    let model_dir = PathBuf::from(model_dir_str);
    let prefix = "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0";
    let weight_key = format!("{prefix}.weight");

    let index_path = model_dir.join("model.safetensors.index.json");
    if !index_path.is_file() {
        return Ok(());
    }
    let raw_index = fs::read_to_string(&index_path).map_err(|source| ModelError::ConfigIo {
        path: index_path,
        source,
    })?;
    let parsed: serde_json::Value = serde_json::from_str(&raw_index)?;
    let Some(shard_name) = parsed
        .get("weight_map")
        .and_then(|wm| wm.get(&weight_key))
        .and_then(serde_json::Value::as_str)
    else {
        return Ok(());
    };
    let shard_path = model_dir.join(shard_name);
    let mmap_shard = SafetensorsMmap::open(&shard_path)?;
    let cfg = ModelConfig::from_dir(&model_dir)?;
    let spec = cfg
        .quantization
        .resolve(prefix)
        .cloned()
        .unwrap_or(QuantizationSpec {
            bits: 4,
            group_size: 64,
            mode: "affine".to_owned(),
        });

    let mmap_table = MmapQuantizedTable::from_shard(&mmap_shard, prefix, &spec)?;
    let sample_rows = [0usize, 1, 42, 1_000, 65_535, mmap_table.num_rows() - 1];
    let mut cache = QuantizedRowCache::new(64 * 1024, mmap_table.packed_row_bytes());
    let mmap_out = mmap_table.gather_rows(&backend, &sample_rows, Some(&mut cache), 0)?;

    let mut store = WeightStore::open(&model_dir)?;
    let ram_emb = store.take_embedding(prefix, &cfg.quantization)?;
    let idx_i32: Vec<i32> = sample_rows
        .iter()
        .map(|&r| i32::try_from(r).unwrap_or(0))
        .collect();
    let idx_t = backend.tensor_from_i32(&idx_i32, &TensorShape::new(vec![idx_i32.len()]))?;
    let ram_out = ram_emb.forward(&backend, &idx_t)?;

    assert_eq!(mmap_out.shape(), ram_out.shape());
    assert_eq!(mmap_out.to_vec_f32()?, ram_out.to_vec_f32()?);
    Ok(())
}
