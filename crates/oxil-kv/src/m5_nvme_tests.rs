//! `M5NvmeStore` roundtrip, corruption, LRU, dedup, and write-wear tests.

use std::fs;
use std::sync::Arc;

use crate::KvError;
use crate::m5_format::{M5ChunkMeta, M5ChunkRecord, M5SectionMask, hash32_to_hex};
use crate::m5_format::{M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_MTP};
use crate::m5_nvme_store::M5NvmeStore;
use crate::write_budget::WriteBudgetGuard;

fn make_record(
    id: u8,
    tok_start: u32,
    tok_len: u32,
    fp: [u8; 32],
    with_gdp: bool,
) -> M5ChunkRecord {
    let kv_bytes = vec![id.wrapping_add(1); 6000];
    let idx_bytes = vec![id.wrapping_add(2); 2048];
    let gdp_bytes = if with_gdp {
        vec![id.wrapping_add(3); 8192]
    } else {
        Vec::new()
    };
    M5ChunkRecord {
        meta: M5ChunkMeta {
            flags: M5S1_FLAG_HAS_MTP | if with_gdp { M5S1_FLAG_HAS_GDP } else { 0 },
            kv_mode: 1,
            tok_start,
            tok_len,
            num_dsa_layers: 8,
            num_gdp_layers: 32,
            dsa_kv_row_bytes: 288,
            dsa_idx_row_bytes: 132,
            model_fingerprint: fp,
            prefix_hash: *blake3::hash(&[b'p', id]).as_bytes(),
            content_hash: *blake3::hash(&[b'c', id]).as_bytes(),
            kv_len: u64::try_from(kv_bytes.len()).unwrap_or(0),
            idx_len: u64::try_from(idx_bytes.len()).unwrap_or(0),
            gdp_len: u64::try_from(gdp_bytes.len()).unwrap_or(0),
            hypic_len: 0,
            kv_idx_blake3: [0u8; 32],
            gdp_blake3: [0u8; 32],
            hypic_blake3: [0u8; 32],
            anchor32_hash: 0xDEAD_BEEF_0000_0000u64 | u64::from(id),
        },
        kv_bytes,
        idx_bytes,
        gdp_bytes,
        hypic_bytes: Vec::new(),
    }
}

#[test]
fn m5s1_roundtrip_parallel_hydration_and_corruption_detection() {
    let root = std::env::temp_dir().join(format!("oxil_m5s1_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let fp = *blake3::hash(b"mistral5-test-fp").as_bytes();

    let store = M5NvmeStore::open(&root, 1024 * 1024 * 10, fp);
    assert!(store.is_ok());
    let Ok(store) = store else { return };

    let mut hashes = Vec::new();
    for i in 0..6u8 {
        let rec = make_record(i, u32::from(i) * 512, 512, fp, true);
        hashes.push(rec.meta.prefix_hash);
        let queued = store.put_async(rec);
        assert!(queued.is_ok());
    }
    store.flush();
    assert_eq!(store.stats().chunk_count, 6);

    // Cold reopen from disk — must rebuild index from 512-byte headers only.
    drop(store);
    let reopened = M5NvmeStore::open(&root, 1024 * 1024 * 10, fp);
    assert!(reopened.is_ok());
    let Ok(reopened) = reopened else { return };
    assert_eq!(reopened.stats().chunk_count, 6);

    // Parallel hydrate chain: intermediate chunks skip GDP, last chunk loads GDP.
    let hydrated = reopened.hydrate_prefix_chain(&hashes, true);
    assert!(hydrated.is_ok());
    let Ok(chain) = hydrated else { return };
    assert_eq!(chain.len(), 6);
    for (i, rec) in chain.iter().enumerate() {
        assert_eq!(rec.kv_bytes.len(), 6000);
        assert_eq!(rec.idx_bytes.len(), 2048);
        if i + 1 == chain.len() {
            assert_eq!(rec.gdp_bytes.len(), 8192);
        } else {
            assert_eq!(rec.gdp_bytes.len(), 0);
        }
    }

    // Flip 1 byte in chunk 2 KV payload -> BLAKE3 verification must catch and invalidate.
    let hex = hash32_to_hex(&hashes[2]);
    let path2 = reopened
        .root_dir()
        .join(&hex[..2])
        .join(format!("{hex}.m5s1"));
    let Ok(mut raw) = fs::read(&path2) else {
        return;
    };
    raw[4100] ^= 0xFF;
    assert!(fs::write(&path2, &raw).is_ok());
    let err = reopened.load_by_prefix(&hashes[2], M5SectionMask::KV_ONLY);
    assert!(matches!(err, Err(KvError::CorruptedPage { .. })));
    assert!(reopened.lookup_prefix(&hashes[2]).is_none());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn m5s1_lru_eviction_enforces_max_bytes() {
    let root = std::env::temp_dir().join(format!("oxil_m5s1_lru_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let fp = *blake3::hash(b"mistral5-lru-fp").as_bytes();

    // Each record is 4096 (hdr) + 8192 (kv) + 4096 (idx) + 8192 (gdp) = 24576 B.
    // Cap at 60_000 B -> at most 2 chunks survive.
    let Ok(store) = M5NvmeStore::open(&root, 60_000, fp) else {
        return;
    };
    let mut hashes = Vec::new();
    for i in 0..4u8 {
        let rec = make_record(i, u32::from(i) * 512, 512, fp, true);
        hashes.push(rec.meta.prefix_hash);
        let _ = store.put_async(rec);
        store.flush();
    }
    let st = store.stats();
    assert!(st.total_bytes <= 60_000);
    assert_eq!(st.chunk_count, 2);
    assert!(store.lookup_prefix(&hashes[0]).is_none());
    assert!(store.lookup_prefix(&hashes[1]).is_none());
    assert!(store.lookup_prefix(&hashes[2]).is_some());
    assert!(store.lookup_prefix(&hashes[3]).is_some());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn unchanged_content_is_not_rewritten_and_budget_degrades_to_ram() {
    let root = std::env::temp_dir().join(format!("oxil_m5s1_dedup_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let fp = *blake3::hash(b"mistral5-dedup-fp").as_bytes();
    let Ok(store) = M5NvmeStore::open(&root, 0, fp) else {
        return;
    };
    let budget = Arc::new(WriteBudgetGuard::new(64 * 1024));
    let store = store.with_write_budget(Arc::clone(&budget));
    assert!(matches!(
        store.put_async(make_record(1, 512, 512, fp, true)),
        Ok(true)
    ));
    store.flush();
    // Same content and position under a new prefix chain (an earlier edit): no rewrite.
    let mut edited = make_record(1, 512, 512, fp, true);
    edited.meta.prefix_hash = *blake3::hash(b"edited-prefix").as_bytes();
    assert!(store.covers_content(&edited.meta));
    assert!(matches!(store.put_async(edited), Ok(false)));
    // Distinct content past the budget is rejected without touching disk.
    for i in 2..12u8 {
        let _ = store.put_async(make_record(i, u32::from(i) * 512, 512, fp, true));
    }
    store.flush();
    assert!(budget.used_bytes() <= 64 * 1024);
    assert!(store.stats().chunk_count < 4);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cache_hits_leave_mtime_untouched_and_no_fsync_remains() {
    let root = std::env::temp_dir().join(format!("oxil_m5s1_mtime_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let fp = *blake3::hash(b"mistral5-mtime-fp").as_bytes();
    let Ok(store) = M5NvmeStore::open(&root, 0, fp) else {
        return;
    };
    let rec = make_record(1, 0, 512, fp, true);
    let hash = rec.meta.prefix_hash;
    assert!(store.put_async(rec).is_ok());
    store.flush();
    let hex = hash32_to_hex(&hash);
    let path = store.root_dir().join(&hex[..2]).join(format!("{hex}.m5s1"));
    let mtime = || fs::metadata(&path).and_then(|m| m.modified()).ok();
    let before = mtime();
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert!(matches!(
        store.load_by_prefix(&hash, M5SectionMask::KV_AND_GDP),
        Ok(Some(_))
    ));
    assert!(store.hydrate_prefix_chain(&[hash], true).is_ok());
    assert_eq!(before, mtime());
    for src in [include_str!("m5_nvme_store.rs"), include_str!("disk.rs")] {
        assert!(!src.contains("sync_data") && !src.contains("sync_all"));
    }
    let _ = fs::remove_dir_all(&root);
}
