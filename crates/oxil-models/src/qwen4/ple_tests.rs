//! Unit parity tests for [`PleLayer`] comparing `Ram` vs `Mmap` across sharded and per-head layouts.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use oxil_backend::{SafetensorsShard, TensorShape};

use super::*;
use crate::config::{ModelArchitecture, ModelConfig, QuantizationSpec};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, ModelError> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "oxil_ple_parity_{}_{}_{}",
            std::process::id(),
            seq,
            tag
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|source| ModelError::ConfigIo {
            path: dir.clone(),
            source,
        })?;
        Ok(Self(dir))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[allow(clippy::cast_precision_loss)]
fn synth_bf16(b: &MlxBackend, rows: usize, cols: usize, seed: usize) -> Result<Tensor, ModelError> {
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| (((i.wrapping_mul(31 + seed) + 17 * seed) % 131) as f32 / 131.0 - 0.5) * 0.4)
        .collect();
    Ok(b.cast_bf16(&b.tensor_from_f32(&vals, &TensorShape::new(vec![rows, cols]))?)?)
}

fn run_ple_parity(per_head_layout: bool, row_cache_bytes: usize) -> Result<(), ModelError> {
    let b = oxil_backend::require_metal_backend!();
    let tag = if per_head_layout {
        "per_head"
    } else {
        "sharded"
    };
    let dir_guard = TempDirGuard::new(tag)?;
    let dir = &dir_guard.0;

    // 2-head synthetic PLE (ngram_size=2, heads_per_ngram=2 -> 2 heads * 64 = 128 dim, hidden=64, hc=2).
    let cfg_json = r#"{
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 64, "hc_count": 2, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "num_experts": 4, "num_experts_per_tok": 2, "max_position_embeddings": 1024,
            "ple_layer_ids": [2], "ple_embed_dim": 128, "ple_conv_kernel_size": 2,
            "ngram_size": 2, "heads_per_ngram": 2, "split_ngram_parts": 2,
            "ngram_vocab_size_base": 10, "seed": 1234,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32, "vocab_size": 100
        },
        "quantization": { "bits": 4, "group_size": 64, "mode": "affine" }
    }"#;
    let cfg = ModelConfig::from_json_str("synth-ple", cfg_json)?;
    let ModelArchitecture::Qwen4Moe(text) = cfg.architecture else {
        return Err(ModelError::UnsupportedArchitecture("expected qwen4".into()));
    };

    let mut shard = SafetensorsShard::new_empty();
    let prefix = "model.layers.1.ple";
    let emb_prefix = format!("{prefix}.ple_embedding");
    if per_head_layout {
        // Primes after 9: 11 and 13; omit metadata tensors to exercise deterministic derivation.
        for (h, rows) in [(0usize, 11usize), (1usize, 13usize)] {
            let q = b.quantize_affine(&synth_bf16(&b, rows, 64, 10 + h)?, 64, 3)?;
            let k = format!("{emb_prefix}.ngram_embedding.{h}");
            shard.insert(&format!("{k}.weight"), &q.weight);
            shard.insert(&format!("{k}.scales"), &q.scales);
            shard.insert(&format!("{k}.biases"), &q.biases);
        }
    } else {
        shard.insert(
            &format!("{emb_prefix}.layer_multipliers"),
            &b.tensor_from_i64(&[17, 29], &TensorShape::new(vec![2]))?,
        );
        shard.insert(
            &format!("{emb_prefix}.ngram_heads_vocab_sizes"),
            &b.tensor_from_i64(&[11, 13], &TensorShape::new(vec![2]))?,
        );
        shard.insert(
            &format!("{emb_prefix}.ngram_heads_offsets"),
            &b.tensor_from_i64(&[0, 11], &TensorShape::new(vec![2]))?,
        );
        for s in 0..2usize {
            let q = b.quantize_affine(&synth_bf16(&b, 12, 64, 20 + s)?, 64, 4)?;
            let k = format!("{emb_prefix}.ngram_embedding.shards.{s}");
            shard.insert(&format!("{k}.weight"), &q.weight);
            shard.insert(&format!("{k}.scales"), &q.scales);
            shard.insert(&format!("{k}.biases"), &q.biases);
        }
    }
    for (name, out_rows, seed) in [("key_proj", 128, 30), ("value_proj", 64, 31)] {
        let q = b.quantize_affine(&synth_bf16(&b, out_rows, 128, seed)?, 64, 4)?;
        shard.insert(&format!("{prefix}.{name}.weight"), &q.weight);
        shard.insert(&format!("{prefix}.{name}.scales"), &q.scales);
        shard.insert(&format!("{prefix}.{name}.biases"), &q.biases);
    }
    let conv_w = b.reshape(&synth_bf16(&b, 128, 2, 40)?, &[128, 1, 2])?;
    let nk = b.reshape(&synth_bf16(&b, 1, 64, 41)?, &[64])?;
    let nq = b.reshape(&synth_bf16(&b, 1, 64, 42)?, &[64])?;
    let nc = b.reshape(&synth_bf16(&b, 1, 64, 43)?, &[64])?;
    shard.insert(&format!("{prefix}.conv1d.weight"), &conv_w);
    shard.insert(&format!("{prefix}.norm_key.weight"), &nk);
    shard.insert(&format!("{prefix}.norm_query.weight"), &nq);
    shard.insert(&format!("{prefix}.norm_conv.weight"), &nc);
    shard.save(&dir.join("model.safetensors"))?;

    let mut quant = cfg.quantization.clone();
    if per_head_layout {
        for h in 0..2 {
            quant.overrides.insert(
                format!("{emb_prefix}.ngram_embedding.{h}"),
                QuantizationSpec {
                    bits: 3,
                    group_size: 64,
                    mode: "affine".into(),
                },
            );
        }
    }

    let mut store_ram = WeightStore::open(dir)?;
    let ram_ple = PleLayer::load(
        &b,
        &mut store_ram,
        prefix,
        &text,
        &quant,
        0,
        ResolvedPleBacking::Ram,
        0,
    )?;
    let mut store_mmap = WeightStore::open(dir)?;
    let mmap_ple = PleLayer::load(
        &b,
        &mut store_mmap,
        prefix,
        &text,
        &quant,
        0,
        ResolvedPleBacking::Mmap,
        row_cache_bytes,
    )?;
    assert!(!ram_ple.is_mmap());
    assert!(mmap_ple.is_mmap());

    let mut c_ram = GdnLayerCache::default();
    let mut c_mmap = GdnLayerCache::default();
    for (toks, seed) in [
        (vec![TokenId(3), TokenId(11), TokenId(42), TokenId(7)], 50),
        (vec![TokenId(11)], 51),
        (
            vec![
                TokenId(42),
                TokenId(7),
                TokenId(3),
                TokenId(11),
                TokenId(9),
                TokenId(15),
                TokenId(2),
                TokenId(8),
            ],
            52,
        ),
    ] {
        let h = b.reshape(
            &synth_bf16(&b, toks.len(), 128, seed)?,
            &[1, to_i32(toks.len())?, 128],
        )?;
        let out_ram = ram_ple.forward(&b, &h, &toks, &mut c_ram)?;
        let out_mmap = mmap_ple.forward(&b, &h, &toks, &mut c_mmap)?;
        assert_eq!(out_ram.to_vec_f32()?, out_mmap.to_vec_f32()?);
        let parents: Vec<i8> = (0..toks.len())
            .map(|i| {
                if i == 0 {
                    -1
                } else {
                    i8::try_from(i - 1).unwrap_or(0)
                }
            })
            .collect();
        let ref_emb = ram_ple.lookup_embeddings_for_direct(&b, &toks, &parents, &c_ram)?;
        let (ram_in, ram_f16) = ram_ple
            .lookup_embeddings_inline_direct(&b, &toks, &parents, &c_ram)?
            .ok_or_else(|| ModelError::InvalidShape("expected inline RAM PLE".into()))?;
        let (mmap_in, mmap_f16) = mmap_ple
            .lookup_embeddings_inline_direct(&b, &toks, &parents, &c_mmap)?
            .ok_or_else(|| ModelError::InvalidShape("expected inline Mmap PLE".into()))?;
        assert_eq!(ram_f16, mmap_f16);
        assert_eq!(ram_in, mmap_in);
        let shape = [1, to_i32(toks.len())?, 128];
        let inline_t = b.tensor_from_u16_act(&ram_in, &shape, ram_f16)?;
        assert_eq!(ref_emb.to_vec_f32()?, inline_t.to_vec_f32()?);
    }
    if row_cache_bytes > 0 {
        assert!(
            mmap_ple
                .cache_stats()
                .is_some_and(|s| s.hits > 0 && s.misses > 0)
        );
    } else {
        assert!(
            mmap_ple
                .cache_stats()
                .is_some_and(|s| s.entries == 0 && s.misses > 0)
        );
    }
    Ok(())
}

#[test]
fn ple_layer_ram_vs_mmap_bit_exact_for_sharded_and_per_head_layouts() -> Result<(), ModelError> {
    run_ple_parity(false, 4096)?;
    run_ple_parity(true, 4096)?;
    run_ple_parity(false, 0)?;
    Ok(())
}

#[test]
fn ple_layer_rejects_zero_vocab_and_oversized_hash_range() -> Result<(), ModelError> {
    let b = oxil_backend::require_metal_backend!();
    let dir_guard = TempDirGuard::new("bad_hash")?;
    let dir = &dir_guard.0;
    let cfg_json = r#"{
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 64, "hc_count": 2, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "num_experts": 4, "num_experts_per_tok": 2, "max_position_embeddings": 1024,
            "ple_layer_ids": [2], "ple_embed_dim": 128, "ple_conv_kernel_size": 2,
            "ngram_size": 2, "heads_per_ngram": 2, "split_ngram_parts": 1,
            "ngram_vocab_size_base": 10, "seed": 1234,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32, "vocab_size": 100
        },
        "quantization": { "bits": 4, "group_size": 64, "mode": "affine" }
    }"#;
    let cfg = ModelConfig::from_json_str("bad-ple", cfg_json)?;
    let ModelArchitecture::Qwen4Moe(text) = cfg.architecture else {
        return Err(ModelError::UnsupportedArchitecture("expected qwen4".into()));
    };
    let mut shard = SafetensorsShard::new_empty();
    let prefix = "model.layers.1.ple";
    let emb = format!("{prefix}.ple_embedding");
    shard.insert(
        &format!("{emb}.layer_multipliers"),
        &b.tensor_from_i64(&[17, 29], &TensorShape::new(vec![2]))?,
    );
    // Head 0 has illegal vocab=0 (would panic in rem_euclid(0) without load-time validation).
    shard.insert(
        &format!("{emb}.ngram_heads_vocab_sizes"),
        &b.tensor_from_i64(&[0, 13], &TensorShape::new(vec![2]))?,
    );
    shard.insert(
        &format!("{emb}.ngram_heads_offsets"),
        &b.tensor_from_i64(&[0, 11], &TensorShape::new(vec![2]))?,
    );
    let q = b.quantize_affine(&synth_bf16(&b, 16, 64, 70)?, 64, 4)?;
    shard.insert(&format!("{emb}.ngram_embedding.shards.0.weight"), &q.weight);
    shard.insert(&format!("{emb}.ngram_embedding.shards.0.scales"), &q.scales);
    shard.insert(&format!("{emb}.ngram_embedding.shards.0.biases"), &q.biases);
    shard.save(&dir.join("model.safetensors"))?;

    let mut store = WeightStore::open(dir)?;
    let res = PleLayer::load(
        &b,
        &mut store,
        prefix,
        &text,
        &cfg.quantization,
        0,
        ResolvedPleBacking::Mmap,
        4096,
    );
    assert!(res.is_err(), "expected PleLayer::load to reject vocab=0");
    Ok(())
}

#[test]
fn ple_mmap_refuses_unquantized_ple_instead_of_silently_loading_ram() -> Result<(), ModelError> {
    let b = oxil_backend::require_metal_backend!();
    let dir_guard = TempDirGuard::new("dense_ple_mmap")?;
    let dir = &dir_guard.0;
    let cfg_json = r#"{
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 64, "hc_count": 2, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "num_experts": 4, "num_experts_per_tok": 2, "max_position_embeddings": 1024,
            "ple_layer_ids": [2], "ple_embed_dim": 128, "ple_conv_kernel_size": 2,
            "ngram_size": 2, "heads_per_ngram": 2, "split_ngram_parts": 1,
            "ngram_vocab_size_base": 10, "seed": 1234,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32, "vocab_size": 100
        }
    }"#;
    let cfg = ModelConfig::from_json_str("dense-ple", cfg_json)?;
    let ModelArchitecture::Qwen4Moe(text) = cfg.architecture else {
        return Err(ModelError::UnsupportedArchitecture("expected qwen4".into()));
    };
    let mut shard = SafetensorsShard::new_empty();
    let prefix = "model.layers.1.ple";
    let emb = format!("{prefix}.ple_embedding");
    shard.insert(
        &format!("{emb}.layer_multipliers"),
        &b.tensor_from_i64(&[17, 29], &TensorShape::new(vec![2]))?,
    );
    shard.insert(
        &format!("{emb}.ngram_heads_vocab_sizes"),
        &b.tensor_from_i64(&[13, 13], &TensorShape::new(vec![2]))?,
    );
    shard.insert(
        &format!("{emb}.ngram_heads_offsets"),
        &b.tensor_from_i64(&[0, 13], &TensorShape::new(vec![2]))?,
    );
    // Unquantized BF16 PLE shard (no `.scales`), mimicking `-ngram-mtp` 41 GB checkpoints.
    shard.insert(
        &format!("{emb}.ngram_embedding.shards.0.weight"),
        &synth_bf16(&b, 26, 64, 90)?,
    );
    shard.save(&dir.join("model.safetensors"))?;

    let mut store = WeightStore::open(dir)?;
    let res = PleLayer::load(
        &b,
        &mut store,
        prefix,
        &text,
        &cfg.quantization,
        0,
        ResolvedPleBacking::Mmap,
        4096,
    );
    assert!(
        matches!(res, Err(ModelError::UnsupportedFormat(_))),
        "expected UnsupportedFormat refusing silent 41 GB RAM load"
    );
    Ok(())
}
