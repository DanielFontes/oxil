//! Prefix-boundary manifests (plus optional state overrides) for the Qwen4 `NVMe` tier.

use std::fs;
use std::path::Path;

use oxil_backend::SafetensorsShard;

use crate::KvError;
use crate::disk::{io_err, verify_file_digest};
use crate::hypic_store::PrefixBoundarySnapshot;
use crate::nvme_codec::{BoundaryDiskManifest, FORMAT_VERSION, ManifestDraft, WriteJob};
use crate::types::ChunkHash;

pub(crate) fn prepare_boundary_write_job(
    bounds_dir: &Path,
    snap: &PrefixBoundarySnapshot,
) -> Result<WriteJob, KvError> {
    let hex = snap.chain_hash.to_hex();
    let st_path = bounds_dir.join(format!("{hex}.safetensors"));
    let st_tmp = bounds_dir.join(format!(".{hex}.tmp.safetensors"));
    let json_path = bounds_dir.join(format!("{hex}.json"));
    let json_tmp = bounds_dir.join(format!("{hex}.json.tmp"));

    let mut override_gdn_count = 0usize;
    let mut has_override_ple_conv = false;
    let prepared = if snap.override_gdn_states.is_some()
        || snap.override_conv_states.is_some()
        || snap.override_ple_conv.is_some()
    {
        let mut shard = SafetensorsShard::new_empty();
        if let Some(states) = snap.override_gdn_states.as_ref() {
            override_gdn_count = states.len();
            for (i, t) in states.iter().enumerate() {
                shard.insert(&format!("ov.gdn.{i}"), t);
            }
        }
        if let Some(convs) = snap.override_conv_states.as_ref() {
            for (i, t) in convs.iter().enumerate() {
                shard.insert(&format!("ov.conv.{i}"), t);
            }
        }
        if let Some(ple) = snap.override_ple_conv.as_ref() {
            shard.insert("ov.ple.conv", ple);
            has_override_ple_conv = true;
        }
        Some(shard.prepare_streaming_export()?)
    } else {
        None
    };

    let manifest = BoundaryDiskManifest {
        format_version: FORMAT_VERSION,
        chain_hash_hex: hex,
        total_tokens: snap.total_tokens,
        terminal_chunk_hash_hex: snap.terminal_chunk_hash.to_hex(),
        override_gdn_count,
        has_override_ple_conv,
        override_ple_history: snap.override_ple_history.clone(),
        safetensors_blake3: None,
    };
    Ok(WriteJob {
        shard: prepared,
        st_tmp,
        st_path,
        json_tmp,
        json_path,
        manifest: ManifestDraft::Boundary(manifest),
    })
}

pub(crate) fn load_boundary_files(
    bounds_dir: &Path,
    chain_hash: ChunkHash,
) -> Result<PrefixBoundarySnapshot, KvError> {
    let hex = chain_hash.to_hex();
    let json_path = bounds_dir.join(format!("{hex}.json"));
    let raw_json = fs::read(&json_path).map_err(io_err)?;
    let m: BoundaryDiskManifest =
        serde_json::from_slice(&raw_json).map_err(|e| KvError::Io(e.to_string()))?;
    let terminal_chunk_hash = ChunkHash::from_hex(&m.terminal_chunk_hash_hex).ok_or_else(|| {
        KvError::Io("invalid terminal_chunk_hash_hex in boundary manifest".into())
    })?;

    let (override_gdn_states, override_conv_states, override_ple_conv) =
        if let Some(expected_digest) = m.safetensors_blake3.as_deref() {
            let st_path = bounds_dir.join(format!("{hex}.safetensors"));
            verify_file_digest(&st_path, expected_digest, chain_hash)?;
            let mut shard = SafetensorsShard::load(&st_path)?;
            let mut gdn = Vec::with_capacity(m.override_gdn_count);
            let mut conv = Vec::with_capacity(m.override_gdn_count);
            for i in 0..m.override_gdn_count {
                gdn.push(shard.take(&format!("ov.gdn.{i}"))?);
                conv.push(shard.take(&format!("ov.conv.{i}"))?);
            }
            let ple = if m.has_override_ple_conv {
                Some(shard.take("ov.ple.conv")?)
            } else {
                None
            };
            (Some(gdn), Some(conv), ple)
        } else {
            (None, None, None)
        };

    Ok(PrefixBoundarySnapshot {
        chain_hash,
        total_tokens: m.total_tokens,
        terminal_chunk_hash,
        override_gdn_states,
        override_conv_states,
        override_ple_conv,
        override_ple_history: m.override_ple_history,
    })
}
