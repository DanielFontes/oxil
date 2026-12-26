//! Qwen4 SSD admission: short, parked, and tiny-chunk turns write nothing; eviction spills;
//! reads never mutate files.

use std::fs;
use std::path::{Path, PathBuf};

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape, TokenId};

use crate::disk::{dir_bytes, walk_files};
use crate::{
    CachedChunkEntry, ChunkHash, ChunkReuseMode, DriftGuardConfig, GdnFileTransition,
    GdnLayerTransition, HypicStore, KvError, PlannedChunk, PlannerConfig, PreRopeChunk,
    PrefixBoundarySnapshot, SsdWriteConfig, SsdWritePolicy,
};

fn bf16(backend: &MlxBackend, shape: Vec<usize>) -> Result<Tensor, KvError> {
    let n = shape.iter().product();
    let f = backend.tensor_from_f32(&vec![0.25; n], &TensorShape::new(shape))?;
    Ok(backend.cast_bf16(&f)?)
}

/// Records one chunk of `token_len` tokens, returning its `(content, chain)` hashes.
fn record(
    backend: &MlxBackend,
    store: &mut HypicStore,
    tag: u32,
    token_len: usize,
) -> Result<(ChunkHash, ChunkHash), KvError> {
    let toks = [TokenId(tag)];
    let hash = ChunkHash::compute("tier", &toks);
    let chain = ChunkHash::compute("tier-chain", &toks);
    let entry = CachedChunkEntry {
        hash,
        token_len,
        qsa: PreRopeChunk {
            token_len,
            layers: Vec::new(),
        },
        gdn: GdnFileTransition {
            token_len,
            layers: vec![GdnLayerTransition {
                s_end: bf16(backend, vec![1, 4, 4, 4])?,
                full: None,
                body: None,
                seam_tokens: 0,
                conv_state_end: bf16(backend, vec![1, 3, 8])?,
                s_seam_reference: None,
            }],
            ple_conv_state_end: None,
            ple_token_history_end: Vec::new(),
        },
    };
    let snap = PrefixBoundarySnapshot::referencing_chunk(chain, token_len, hash);
    store.insert_chunk_checked(entry, Some(snap))?;
    Ok((hash, chain))
}

fn open(tag: &str, policy: SsdWritePolicy) -> Result<(HypicStore, PathBuf), KvError> {
    let dir = std::env::temp_dir().join(format!("oxil_tier_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut store =
        HypicStore::open_tiered(PlannerConfig::default(), DriftGuardConfig::default(), &dir)?;
    store.set_write_config(SsdWriteConfig {
        policy,
        ..SsdWriteConfig::default()
    });
    Ok((store, dir))
}

fn written(store: &HypicStore, dir: &Path) -> Result<u64, KvError> {
    store.flush_ssd()?;
    Ok(dir_bytes(dir))
}

#[test]
fn short_parked_and_tiny_turns_write_zero_bytes() -> Result<(), KvError> {
    let backend = oxil_backend::require_metal_backend!();
    for policy in [SsdWritePolicy::Eviction, SsdWritePolicy::Always] {
        let (mut store, dir) = open("zero", policy)?;
        store.begin_request(16_383);
        let (short, _) = record(&backend, &mut store, 1, 8_000)?;
        store.begin_request(100_000);
        store.set_ssd_record_allowed(false);
        record(&backend, &mut store, 2, 8_000)?;
        store.set_ssd_record_allowed(true);
        record(&backend, &mut store, 3, 20)?;
        assert_eq!(written(&store, &dir)?, 0);
        store.evict_all_ram();
        assert_eq!(written(&store, &dir)?, 0);
        assert!(
            !store.has_chunk(short),
            "no phantom hit for a RAM-only chunk"
        );
        let _ = fs::remove_dir_all(&dir);
    }
    Ok(())
}

#[test]
fn eviction_policy_writes_only_on_evict_and_reads_leave_mtimes() -> Result<(), KvError> {
    let backend = oxil_backend::require_metal_backend!();
    let (mut store, dir) = open("spill", SsdWritePolicy::Eviction)?;
    store.begin_request(20_000);
    let (hash, chain_hash) = record(&backend, &mut store, 1, 4_096)?;
    assert_eq!(written(&store, &dir)?, 0);
    store.evict_all_ram();
    assert!(written(&store, &dir)? > 0);
    assert!(store.has_chunk(hash) && store.has_chain(chain_hash));

    let mtimes = || -> Vec<_> {
        let mut files: Vec<_> = walk_files(&dir)
            .into_iter()
            .map(|(p, m)| (p, m.modified().ok()))
            .collect();
        files.sort();
        files
    };
    let before = mtimes();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let plan = [PlannedChunk {
        hash,
        chain_hash,
        prompt_offset: 0,
        token_len: 4_096,
        mode: ChunkReuseMode::ExactPrefixBoundary,
    }];
    assert_eq!(store.hydrate_for_plan(&backend, &plan)?, 1);
    assert_eq!(before, mtimes());
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn eviction_prefers_ssd_spillable_chunks_over_ram_only_root_prefix() -> Result<(), KvError> {
    let backend = oxil_backend::require_metal_backend!();
    let (mut store, dir) = open("root_prefix_preserve", SsdWritePolicy::Eviction)?;
    store.begin_request(20_000);
    // Chunk 0 (< min_chunk_tokens=2048): RAM-only root system prompt.
    let (root_h, root_c) = record(&backend, &mut store, 10, 500)?;
    let one_chunk_bytes = store.total_bytes();
    assert!(one_chunk_bytes > 0);
    // Chunk 1 (>= min_chunk_tokens=2048): SSD-admitted body chunk.
    let (body_h, body_c) = record(&backend, &mut store, 11, 4_096)?;
    assert!(store.total_bytes() > one_chunk_bytes);

    // Tight 1-chunk RAM budget must spill `body` to SSD while keeping RAM-only `root` alive.
    let evicted = store.evict_ram_to_budget(one_chunk_bytes);
    assert_eq!(evicted, 1);
    assert!(written(&store, &dir)? > 0);
    assert!(
        store.has_chunk(root_h) && store.has_chain(root_c),
        "RAM-only root prefix chunk should survive while SSD-spillable chunks spill first"
    );
    assert!(
        store.has_chunk(body_h) && store.has_chain(body_c),
        "SSD-spilled body chunk must remain hit-eligible on NVMe"
    );

    // Zero budget (memory pressure) must still evict everything cleanly.
    store.evict_ram_to_budget(0);
    assert_eq!(store.total_bytes(), 0);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
