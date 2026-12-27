//! Integration tests for Milestone 4B `NVMe` SSD `HYPIC-Qwen4` persistence, cold reopen,
//! LRU RAM eviction, and fail-closed Blake3 corruption detection.
#![allow(clippy::float_cmp, reason = "NVMe round trips must be exact")]

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, GdnAffineInt8, MlxBackend, Tensor, TensorShape, TokenId};
use oxil_kv::{
    CachedChunkEntry, ChunkHash, ChunkReuseMode, DriftGuardConfig, GdnFileTransition,
    GdnLayerTransition, HypicStore, KvError, PlannerConfig, PreRopeChunk, PrefixBoundarySnapshot,
    QsaLayerChunk,
};

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!("oxil_nvme_test_{tag}_{nanos}"))
}

fn make_bf16(backend: &MlxBackend, vals: &[f32], shape: Vec<usize>) -> Result<Tensor, KvError> {
    let f = backend.tensor_from_f32(vals, &TensorShape::new(shape))?;
    Ok(backend.cast_bf16(&f)?)
}

#[test]
#[allow(clippy::too_many_lines)]
fn nvme_ssd_roundtrip_cold_reopen_and_blake3_tamper_detection() -> Result<(), KvError> {
    let backend = oxil_backend::require_metal_backend!();
    let dir = unique_temp_dir("roundtrip");

    let tokens: Vec<TokenId> = (100..228).map(TokenId).collect();
    let content_hash = ChunkHash::compute("qwen4-test", &tokens);
    let chain_hash = ChunkHash::compute("qwen4-test-chain", &tokens);

    let k_raw = make_bf16(&backend, &[0.25_f32; 2 * 4 * 8], vec![1, 2, 4, 8])?;
    let v_raw = make_bf16(&backend, &[-0.5_f32; 2 * 4 * 8], vec![1, 2, 4, 8])?;
    let idx_raw = make_bf16(&backend, &[0.75_f32; 4 * 8], vec![1, 4, 8])?;

    let s_end = make_bf16(&backend, &[0.125_f32; 4 * 4 * 4], vec![1, 4, 4, 4])?;
    let conv_end = make_bf16(&backend, &[0.5_f32; 3 * 8], vec![1, 3, 8])?;
    let m_act = make_bf16(&backend, &[0.9_f32; 2 * 4 * 4], vec![1, 2, 4, 4])?;
    let u_act = make_bf16(&backend, &[-0.2_f32; 2 * 4 * 4], vec![1, 2, 4, 4])?;
    let seam_ref = backend.quantize_per_row_int8(&make_bf16(
        &backend,
        &[0.3_f32; 4 * 32],
        vec![1, 4, 1, 32],
    )?)?;
    let ple_conv = make_bf16(&backend, &[0.4_f32; 4 * 8], vec![1, 4, 8])?;

    let entry = CachedChunkEntry {
        hash: content_hash,
        token_len: tokens.len(),
        qsa: PreRopeChunk {
            token_len: tokens.len(),
            layers: vec![QsaLayerChunk {
                pre_rope_k: k_raw.clone(),
                values: v_raw.clone(),
                raw_index_keys: idx_raw.clone(),
                compressed: None,
            }],
        },
        gdn: GdnFileTransition {
            token_len: tokens.len(),
            layers: vec![GdnLayerTransition {
                s_end: s_end.clone(),
                full: Some(GdnAffineInt8 {
                    active_v_heads: vec![0, 3],
                    m_active: m_act.clone(),
                    u_active: u_act.clone(),
                }),
                body: Some(GdnAffineInt8 {
                    active_v_heads: Vec::new(),
                    m_active: backend.cast_bf16(&backend.zeros_f32(&[1, 0, 4, 4])?)?,
                    u_active: backend.cast_bf16(&backend.zeros_f32(&[1, 0, 4, 4])?)?,
                }),
                seam_tokens: 64,
                conv_state_end: conv_end.clone(),
                s_seam_reference: Some(seam_ref),
            }],
            ple_conv_state_end: Some(ple_conv.clone()),
            ple_token_history_end: vec![125, 126, 127],
        },
    };
    let snap = PrefixBoundarySnapshot::referencing_chunk(chain_hash, tokens.len(), content_hash);

    {
        let mut store =
            HypicStore::open_tiered(PlannerConfig::default(), DriftGuardConfig::default(), &dir)?;
        store.insert_chunk_checked(entry, Some(snap))?;
        assert!(store.ssd_bytes() > 0);
        assert_eq!(store.chunk_count(), 1);
        store.evict_all_ram();
        assert_eq!(store.chunk_count(), 0);
        assert_eq!(store.total_bytes(), 0);
    }

    // Reopen completely cold from NVMe SSD (0 GPU RAM at open) and hydrate on demand.
    let mut cold =
        HypicStore::open_tiered(PlannerConfig::default(), DriftGuardConfig::default(), &dir)?;
    assert_eq!(cold.chunk_count(), 0);
    assert!(cold.ssd_bytes() > 0);

    let plan = vec![oxil_kv::PlannedChunk {
        hash: content_hash,
        chain_hash,
        prompt_offset: 0,
        token_len: tokens.len(),
        mode: ChunkReuseMode::ExactPrefixBoundary,
    }];
    let hydrated = cold.hydrate_for_plan(&backend, &plan)?;
    assert_eq!(hydrated, 1);

    let loaded = cold
        .get_chunk(&content_hash)
        .ok_or_else(|| KvError::InvalidRange("missing hydrated chunk".into()))?;
    assert_eq!(loaded.token_len, tokens.len());
    assert_eq!(
        backend.rel_l2_diff(&loaded.qsa.layers[0].pre_rope_k, &k_raw)?,
        0.0
    );
    assert_eq!(
        backend.rel_l2_diff(&loaded.gdn.layers[0].s_end, &s_end)?,
        0.0
    );
    let full = loaded.gdn.layers[0]
        .full
        .as_ref()
        .ok_or_else(|| KvError::InvalidRange("missing full affine".into()))?;
    assert_eq!(full.active_v_heads, vec![0, 3]);
    assert_eq!(backend.rel_l2_diff(&full.m_active, &m_act)?, 0.0);
    assert_eq!(loaded.gdn.ple_token_history_end, vec![125, 126, 127]);

    // Flip 1 byte inside the persisted .safetensors file and verify fail-closed Blake3 rejection.
    let st_file = dir
        .join("chunks")
        .join(format!("{}.safetensors", content_hash.to_hex()));
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&st_file)
        .map_err(|e| KvError::Io(e.to_string()))?;
    f.seek(SeekFrom::End(-1))
        .map_err(|e| KvError::Io(e.to_string()))?;
    f.write_all(&[0xFF])
        .map_err(|e| KvError::Io(e.to_string()))?;
    drop(f);

    cold.evict_all_ram();
    let tampered = cold.hydrate_for_plan(&backend, &plan);
    assert!(matches!(tampered, Err(KvError::CorruptedPage { .. })));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn rope_split_tq4_ssd_roundtrip_and_parallel_blake3_verification() -> Result<(), KvError> {
    let backend = oxil_backend::require_metal_backend!();
    let dir = unique_temp_dir("rope_split_tq4");

    // 4 chunks with real Qwen4 QSA shapes (2 KV heads, 256 head_dim, 64 rotary_dim, 128 idx_dim).
    let mut hashes = Vec::new();
    let mut ref_keys = Vec::new();
    let mut ref_values = Vec::new();
    {
        let mut store =
            HypicStore::open_tiered(PlannerConfig::default(), DriftGuardConfig::default(), &dir)?;
        for c_idx in 0..4usize {
            let base = u32::try_from(c_idx * 100 + 1).unwrap_or(1);
            let toks: Vec<TokenId> = (base..base + 16).map(TokenId).collect();
            let ch = ChunkHash::compute("qwen4-tq4", &toks);
            let chain = ChunkHash::compute("qwen4-tq4-chain", &toks);
            let scale = f32::from(u8::try_from(c_idx + 1).unwrap_or(1)) * 0.1;
            let k_vals: Vec<f32> = (0..2 * 16 * 256)
                .map(|i| (f32::from(u8::try_from(i % 37).unwrap_or(0)) - 18.0) * 0.02 * scale)
                .collect();
            let v_vals: Vec<f32> = (0..2 * 16 * 256)
                .map(|i| (f32::from(u8::try_from(i % 29).unwrap_or(0)) - 14.0) * 0.02 * scale)
                .collect();
            let ix_vals: Vec<f32> = (0..16 * 128)
                .map(|i| (f32::from(u8::try_from(i % 23).unwrap_or(0)) - 11.0) * 0.02 * scale)
                .collect();
            let k_t = make_bf16(&backend, &k_vals, vec![1, 2, 16, 256])?;
            let v_t = make_bf16(&backend, &v_vals, vec![1, 2, 16, 256])?;
            let ix_t = make_bf16(&backend, &ix_vals, vec![1, 16, 128])?;
            let raw_layer = QsaLayerChunk {
                pre_rope_k: k_t.clone(),
                values: v_t.clone(),
                raw_index_keys: ix_t,
                compressed: None,
            };
            // Exercise sub-chunk split + RoPE-split TQ4 compression + sequence concat.
            let p0 = raw_layer
                .slice_tokens(&backend, 0, 8)?
                .compress_rope_split_tq4(&backend, 64)?;
            let p1 = raw_layer
                .slice_tokens(&backend, 8, 16)?
                .compress_rope_split_tq4(&backend, 64)?;
            let merged = QsaLayerChunk::concat_seq(&backend, &[p0, p1])?;
            let s_end = make_bf16(&backend, &[0.1_f32; 4 * 4 * 4], vec![1, 4, 4, 4])?;
            let conv = make_bf16(&backend, &[0.2_f32; 3 * 8], vec![1, 3, 8])?;

            let entry = CachedChunkEntry {
                hash: ch,
                token_len: toks.len(),
                qsa: PreRopeChunk {
                    token_len: toks.len(),
                    layers: vec![merged],
                },
                gdn: GdnFileTransition {
                    token_len: toks.len(),
                    layers: vec![GdnLayerTransition {
                        s_end,
                        full: None,
                        body: None,
                        seam_tokens: 0,
                        conv_state_end: conv,
                        s_seam_reference: None,
                    }],
                    ple_conv_state_end: None,
                    ple_token_history_end: Vec::new(),
                },
            };
            let snap = PrefixBoundarySnapshot::referencing_chunk(chain, (c_idx + 1) * 16, ch);
            store.insert_chunk_checked(entry, Some(snap))?;
            hashes.push((ch, chain));
            ref_keys.push(k_t);
            ref_values.push(v_t);
        }
    }

    // Cold reopen + parallel Blake3 verification across all 4 chunks + zero-copy TQ4 stitch check.
    let mut cold =
        HypicStore::open_tiered(PlannerConfig::default(), DriftGuardConfig::default(), &dir)?;
    let plan: Vec<_> = hashes
        .iter()
        .enumerate()
        .map(|(i, &(hash, chain_hash))| oxil_kv::PlannedChunk {
            hash,
            chain_hash,
            prompt_offset: i * 16,
            token_len: 16,
            mode: ChunkReuseMode::ExactPrefixBoundary,
        })
        .collect();
    assert_eq!(cold.hydrate_for_plan(&backend, &plan)?, 4);

    let loaded0 = cold
        .get_chunk(&hashes[0].0)
        .ok_or_else(|| KvError::InvalidRange("missing chunk 0".into()))?;
    let (k_stitched, v_stitched, _) =
        loaded0.qsa.layers[0].stitch_to_tq4(&backend, 128, 10_000_000.0)?;
    let direct_v = backend.tq4_pack(&ref_values[0], 0)?;
    assert_eq!(
        backend.rel_l2_diff(&v_stitched.codes, &direct_v.codes)?,
        0.0,
        "RoPE-split TQ4 values must load bit-exact zero-copy from NVMe"
    );
    let k_rot_ref = backend.rope(&ref_keys[0], 64, 10_000_000.0, 128)?;
    let k_unpacked = backend.tq4_unpack(&k_stitched, 0, true)?;
    let k_err = backend.rel_l2_diff(&k_unpacked, &k_rot_ref)?;
    assert!(
        k_err < 0.14,
        "RoPE-split TQ4 stitched K error too high: {k_err}"
    );

    // Tamper 1 byte in chunk #3 and verify parallel Blake3 fails closed.
    let tamper_path = dir
        .join("chunks")
        .join(format!("{}.safetensors", hashes[2].0.to_hex()));
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&tamper_path)
        .map_err(|e| KvError::Io(e.to_string()))?;
    f.seek(SeekFrom::End(-1))
        .map_err(|e| KvError::Io(e.to_string()))?;
    f.write_all(&[0xAA])
        .map_err(|e| KvError::Io(e.to_string()))?;
    drop(f);

    cold.evict_all_ram();
    assert!(matches!(
        cold.hydrate_for_plan(&backend, &plan),
        Err(KvError::CorruptedPage { .. })
    ));
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nvme_ssd_lru_quota_evicts_oldest_and_unregisters_matcher() -> Result<(), KvError> {
    let backend = oxil_backend::require_metal_backend!();
    let dir = unique_temp_dir("lru_quota");
    let make_entry = |tag: u32| -> Result<(ChunkHash, ChunkHash, CachedChunkEntry), KvError> {
        let toks: Vec<TokenId> = (tag..tag + 8).map(TokenId).collect();
        let ch = ChunkHash::compute("qwen4-lru", &toks);
        let chain = ChunkHash::compute("qwen4-lru-chain", &toks);
        let k = make_bf16(&backend, &[0.25_f32; 2 * 8 * 16], vec![1, 2, 8, 16])?;
        let v = make_bf16(&backend, &[0.5_f32; 2 * 8 * 16], vec![1, 2, 8, 16])?;
        let ix = make_bf16(&backend, &[0.1_f32; 8 * 16], vec![1, 8, 16])?;
        let s_end = make_bf16(&backend, &[0.1_f32; 4 * 4 * 4], vec![1, 4, 4, 4])?;
        let conv = make_bf16(&backend, &[0.2_f32; 3 * 8], vec![1, 3, 8])?;
        let entry = CachedChunkEntry {
            hash: ch,
            token_len: 8,
            qsa: PreRopeChunk {
                token_len: 8,
                layers: vec![QsaLayerChunk {
                    pre_rope_k: k,
                    values: v,
                    raw_index_keys: ix,
                    compressed: None,
                }],
            },
            gdn: GdnFileTransition {
                token_len: 8,
                layers: vec![GdnLayerTransition {
                    s_end,
                    full: None,
                    body: None,
                    seam_tokens: 0,
                    conv_state_end: conv,
                    s_seam_reference: None,
                }],
                ple_conv_state_end: None,
                ple_token_history_end: Vec::new(),
            },
        };
        Ok((ch, chain, entry))
    };

    let (h0, c0, e0) = make_entry(10)?;
    let (h1, c1, e1) = make_entry(100)?;
    let (h2, c2, e2) = make_entry(200)?;

    // Measure single-chunk footprint first, then set cap to ~2.2x one chunk so inserting #3 evicts #1.
    let single_bytes = {
        let mut probe =
            HypicStore::open_tiered(PlannerConfig::default(), DriftGuardConfig::default(), &dir)?;
        probe.insert_chunk_checked(
            e0,
            Some(PrefixBoundarySnapshot::referencing_chunk(c0, 8, h0)),
        )?;
        probe.ssd_bytes()
    };
    let cap = (single_bytes * 2) + (single_bytes / 4);
    let mut store = HypicStore::open_tiered_with_budget(
        PlannerConfig::default(),
        DriftGuardConfig::default(),
        &dir,
        cap,
    )?;
    std::thread::sleep(std::time::Duration::from_millis(25));
    store.insert_chunk_checked(
        e1,
        Some(PrefixBoundarySnapshot::referencing_chunk(c1, 16, h1)),
    )?;
    let _ = store.ssd_bytes();
    std::thread::sleep(std::time::Duration::from_millis(25));
    store.insert_chunk_checked(
        e2,
        Some(PrefixBoundarySnapshot::referencing_chunk(c2, 24, h2)),
    )?;
    let _ = store.ssd_bytes();

    assert!(store.ssd_bytes() <= cap, "SSD exceeded quota cap {cap}");
    assert!(!store.has_chunk(h0), "oldest chunk should be evicted");
    assert!(!store.has_chain(c0), "oldest boundary should be evicted");
    assert!(store.has_chunk(h2), "newest chunk must survive");

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn evict_ram_for_pressure_clears_matcher_only_without_ssd() -> Result<(), KvError> {
    let backend = oxil_backend::require_metal_backend!();
    assert!(
        backend.recommended_working_set_bytes().as_bytes() > 0,
        "Metal backend must report non-zero recommended working set"
    );

    let make_entry = |tag: u32| -> Result<(ChunkHash, ChunkHash, CachedChunkEntry), KvError> {
        let toks: Vec<TokenId> = (tag..tag + 8).map(TokenId).collect();
        let ch = ChunkHash::compute("qwen4-press", &toks);
        let chain = ChunkHash::compute("qwen4-press-chain", &toks);
        let k = make_bf16(&backend, &[0.25_f32; 2 * 8 * 16], vec![1, 2, 8, 16])?;
        let v = make_bf16(&backend, &[0.5_f32; 2 * 8 * 16], vec![1, 2, 8, 16])?;
        let ix = make_bf16(&backend, &[0.1_f32; 8 * 16], vec![1, 8, 16])?;
        let s_end = make_bf16(&backend, &[0.1_f32; 4 * 4 * 4], vec![1, 4, 4, 4])?;
        let conv = make_bf16(&backend, &[0.2_f32; 3 * 8], vec![1, 3, 8])?;
        let entry = CachedChunkEntry {
            hash: ch,
            token_len: 8,
            qsa: PreRopeChunk {
                token_len: 8,
                layers: vec![QsaLayerChunk {
                    pre_rope_k: k,
                    values: v,
                    raw_index_keys: ix,
                    compressed: None,
                }],
            },
            gdn: GdnFileTransition {
                token_len: 8,
                layers: vec![GdnLayerTransition {
                    s_end,
                    full: None,
                    body: None,
                    seam_tokens: 0,
                    conv_state_end: conv,
                    s_seam_reference: None,
                }],
                ple_conv_state_end: None,
                ple_token_history_end: Vec::new(),
            },
        };
        Ok((ch, chain, entry))
    };

    // 1. In-memory-only store: pressure eviction must drop RAM AND clear matcher (no phantom hits).
    let mut mem_only = HypicStore::new(PlannerConfig::default(), DriftGuardConfig::default());
    let (h_mem, c_mem, e_mem) = make_entry(300)?;
    mem_only.insert_chunk_checked(
        e_mem,
        Some(PrefixBoundarySnapshot::referencing_chunk(c_mem, 8, h_mem)),
    )?;
    assert!(mem_only.has_chunk(h_mem) && mem_only.total_bytes() > 0);
    assert!(mem_only.evict_ram_for_pressure() >= 2);
    assert_eq!(mem_only.total_bytes(), 0);
    assert!(!mem_only.has_chunk(h_mem));
    assert!(!mem_only.has_chain(c_mem));

    // 2. NVMe-tiered store: pressure eviction drops RAM & drains completed writes, keeps SSD matcher.
    let dir = unique_temp_dir("pressure_tiered");
    let mut tiered =
        HypicStore::open_tiered(PlannerConfig::default(), DriftGuardConfig::default(), &dir)?;
    let (h_ssd, c_ssd, e_ssd) = make_entry(400)?;
    tiered.insert_chunk_checked(
        e_ssd,
        Some(PrefixBoundarySnapshot::referencing_chunk(c_ssd, 8, h_ssd)),
    )?;
    tiered.flush_ssd()?;
    assert!(tiered.evict_ram_for_pressure() >= 2);
    assert_eq!(tiered.total_bytes(), 0);
    assert!(tiered.has_chunk(h_ssd));
    assert!(tiered.has_chain(c_ssd));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
