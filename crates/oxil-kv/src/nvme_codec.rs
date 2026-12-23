//! Atomic `.safetensors` + Blake3-verified JSON codec for `NVMe` SSD `HYPIC-Qwen4` persistence.

use std::fs;
use std::path::{Path, PathBuf};

use oxil_backend::{
    GdnAffineInt8, MlxBackend, PreparedSafetensorsShard, QuantizedInt8, SafetensorsShard, Tensor,
    Tq4Tensor,
};
use serde::{Deserialize, Serialize};

use crate::KvError;
use crate::disk::{io_err, verify_file_digest, write_atomic};
use crate::gdn_transition::{GdnFileTransition, GdnLayerTransition};
use crate::hypic_store::CachedChunkEntry;
use crate::pre_rope_store::{
    CompressedQsaPayload, PreRopeChunk, QsaCompressed, QsaLayerChunk, RopeSplitTq4Payload,
};
use crate::types::ChunkHash;

pub(crate) const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct QsaLayerMeta {
    pub compressed: bool,
    #[serde(default)]
    pub rope_split_tq4: bool,
    pub rotary_dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct GdnLayerMeta {
    pub seam_tokens: usize,
    pub full_heads: Option<Vec<i32>>,
    pub body_heads: Option<Vec<i32>>,
    pub has_seam_ref: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChunkDiskManifest {
    pub format_version: u32,
    pub hash_hex: String,
    pub token_len: usize,
    pub safetensors_blake3: String,
    pub qsa_layers: Vec<QsaLayerMeta>,
    pub gdn_layers: Vec<GdnLayerMeta>,
    pub has_ple_conv: bool,
    pub ple_token_history_end: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BoundaryDiskManifest {
    pub format_version: u32,
    pub chain_hash_hex: String,
    pub total_tokens: usize,
    pub terminal_chunk_hash_hex: String,
    pub override_gdn_count: usize,
    pub has_override_ple_conv: bool,
    pub override_ple_history: Option<Vec<i64>>,
    pub safetensors_blake3: Option<String>,
}

pub(crate) enum ManifestDraft {
    Chunk(ChunkDiskManifest),
    Boundary(BoundaryDiskManifest),
}

pub(crate) struct WriteJob {
    pub shard: Option<PreparedSafetensorsShard>,
    pub st_tmp: PathBuf,
    pub st_path: PathBuf,
    pub json_tmp: PathBuf,
    pub json_path: PathBuf,
    pub manifest: ManifestDraft,
}

/// Writes the shard (hashing in the same pass) then its manifest, returning bytes written and
/// the shard so its GPU handles are dropped on the caller's thread.
pub(crate) fn run_write_job(
    job: WriteJob,
) -> Result<(u64, Option<PreparedSafetensorsShard>), KvError> {
    let mut manifest = job.manifest;
    let mut total = 0u64;
    if let Some(prepared) = job.shard.as_ref() {
        let mut hasher = blake3::Hasher::new();
        total += write_atomic(&job.st_tmp, &job.st_path, |tmp| {
            Ok(prepared.write_and_hash(tmp, |chunk| {
                hasher.update(chunk);
            })?)
        })?;
        let digest = hasher.finalize().to_hex().to_string();
        match &mut manifest {
            ManifestDraft::Chunk(m) => m.safetensors_blake3 = digest,
            ManifestDraft::Boundary(m) => m.safetensors_blake3 = Some(digest),
        }
    }
    let json = match &manifest {
        ManifestDraft::Chunk(m) => serde_json::to_vec(m),
        ManifestDraft::Boundary(m) => serde_json::to_vec(m),
    }
    .map_err(|e| KvError::Io(e.to_string()))?;
    write_atomic(&job.json_tmp, &job.json_path, |tmp| {
        fs::write(tmp, &json).map_err(io_err)
    })?;
    Ok((total + u64::try_from(json.len()).unwrap_or(0), job.shard))
}

pub(crate) fn prepare_chunk_write_job(
    chunks_dir: &Path,
    entry: &CachedChunkEntry,
) -> Result<WriteJob, KvError> {
    let hex = entry.hash.to_hex();
    let st_path = chunks_dir.join(format!("{hex}.safetensors"));
    let st_tmp = chunks_dir.join(format!(".{hex}.tmp.safetensors"));
    let json_path = chunks_dir.join(format!("{hex}.json"));
    let json_tmp = chunks_dir.join(format!("{hex}.json.tmp"));

    let mut shard = SafetensorsShard::new_empty();
    let mut qsa_layers = Vec::with_capacity(entry.qsa.layers.len());
    for (idx, layer) in entry.qsa.layers.iter().enumerate() {
        qsa_layers.push(save_qsa_layer(&mut shard, idx, layer));
    }

    let mut gdn_layers = Vec::with_capacity(entry.gdn.layers.len());
    for (idx, layer) in entry.gdn.layers.iter().enumerate() {
        shard.insert(&format!("gdn.{idx}.s_end"), &layer.s_end);
        shard.insert(&format!("gdn.{idx}.conv"), &layer.conv_state_end);
        let full_heads = layer.full.as_ref().map(|f| {
            if !f.active_v_heads.is_empty() {
                shard.insert(&format!("gdn.{idx}.full.m"), &f.m_active);
                shard.insert(&format!("gdn.{idx}.full.u"), &f.u_active);
            }
            f.active_v_heads.clone()
        });
        let body_heads = layer.body.as_ref().map(|b| {
            if !b.active_v_heads.is_empty() {
                shard.insert(&format!("gdn.{idx}.body.m"), &b.m_active);
                shard.insert(&format!("gdn.{idx}.body.u"), &b.u_active);
            }
            b.active_v_heads.clone()
        });
        let has_seam_ref = if let Some(sr) = layer.s_seam_reference.as_ref() {
            insert_qint8(&mut shard, &format!("gdn.{idx}.seam_ref"), sr);
            true
        } else {
            false
        };
        gdn_layers.push(GdnLayerMeta {
            seam_tokens: layer.seam_tokens,
            full_heads,
            body_heads,
            has_seam_ref,
        });
    }
    if let Some(ple) = entry.gdn.ple_conv_state_end.as_ref() {
        shard.insert("ple.conv", ple);
    }

    let prepared = shard.prepare_streaming_export()?;
    let manifest = ChunkDiskManifest {
        format_version: FORMAT_VERSION,
        hash_hex: hex,
        token_len: entry.token_len,
        safetensors_blake3: String::new(),
        qsa_layers,
        gdn_layers,
        has_ple_conv: entry.gdn.ple_conv_state_end.is_some(),
        ple_token_history_end: entry.gdn.ple_token_history_end.clone(),
    };
    Ok(WriteJob {
        shard: Some(prepared),
        st_tmp,
        st_path,
        json_tmp,
        json_path,
        manifest: ManifestDraft::Chunk(manifest),
    })
}

pub(crate) fn verify_chunk_file(chunks_dir: &Path, hash: ChunkHash) -> Result<(), KvError> {
    let hex = hash.to_hex();
    let raw_json = fs::read(chunks_dir.join(format!("{hex}.json"))).map_err(io_err)?;
    let manifest: ChunkDiskManifest =
        serde_json::from_slice(&raw_json).map_err(|e| KvError::Io(e.to_string()))?;
    verify_file_digest(
        &chunks_dir.join(format!("{hex}.safetensors")),
        &manifest.safetensors_blake3,
        hash,
    )
}

pub(crate) fn load_chunk_files(
    chunks_dir: &Path,
    backend: &MlxBackend,
    hash: ChunkHash,
    already_verified: bool,
) -> Result<CachedChunkEntry, KvError> {
    let hex = hash.to_hex();
    let json_path = chunks_dir.join(format!("{hex}.json"));
    let st_path = chunks_dir.join(format!("{hex}.safetensors"));
    let raw_json = fs::read(&json_path).map_err(io_err)?;
    let manifest: ChunkDiskManifest =
        serde_json::from_slice(&raw_json).map_err(|e| KvError::Io(e.to_string()))?;
    if !already_verified {
        verify_file_digest(&st_path, &manifest.safetensors_blake3, hash)?;
    }

    let mut shard = SafetensorsShard::load(&st_path)?;
    let mut qsa_layers = Vec::with_capacity(manifest.qsa_layers.len());
    for (idx, meta) in manifest.qsa_layers.iter().enumerate() {
        qsa_layers.push(load_qsa_layer(backend, &mut shard, idx, meta)?);
    }

    let mut gdn_layers = Vec::with_capacity(manifest.gdn_layers.len());
    for (idx, meta) in manifest.gdn_layers.iter().enumerate() {
        let s_end = shard.take(&format!("gdn.{idx}.s_end"))?;
        let conv_state_end = shard.take(&format!("gdn.{idx}.conv"))?;
        let dk = s_end.shape().get(3).copied().unwrap_or(128);
        let dv = s_end.shape().get(2).copied().unwrap_or(128);
        let full = load_affine_opt(
            backend,
            &mut shard,
            &format!("gdn.{idx}.full"),
            meta.full_heads.as_ref(),
            dv,
            dk,
        )?;
        let body = load_affine_opt(
            backend,
            &mut shard,
            &format!("gdn.{idx}.body"),
            meta.body_heads.as_ref(),
            dv,
            dk,
        )?;
        let s_seam_reference = if meta.has_seam_ref {
            Some(take_qint8(&mut shard, &format!("gdn.{idx}.seam_ref"))?)
        } else {
            None
        };
        gdn_layers.push(GdnLayerTransition {
            s_end,
            full,
            body,
            seam_tokens: meta.seam_tokens,
            conv_state_end,
            s_seam_reference,
        });
    }
    let ple_conv_state_end = if manifest.has_ple_conv {
        Some(shard.take("ple.conv")?)
    } else {
        None
    };

    Ok(CachedChunkEntry {
        hash,
        token_len: manifest.token_len,
        qsa: PreRopeChunk {
            token_len: manifest.token_len,
            layers: qsa_layers,
        },
        gdn: GdnFileTransition {
            token_len: manifest.token_len,
            layers: gdn_layers,
            ple_conv_state_end,
            ple_token_history_end: manifest.ple_token_history_end,
        },
    })
}

fn load_affine_opt(
    backend: &MlxBackend,
    shard: &mut SafetensorsShard,
    prefix: &str,
    heads_opt: Option<&Vec<i32>>,
    dv: usize,
    dk: usize,
) -> Result<Option<GdnAffineInt8>, KvError> {
    let Some(heads) = heads_opt else {
        return Ok(None);
    };
    if heads.is_empty() {
        let key_dim = i32::try_from(dk).unwrap_or(128);
        let val_dim = i32::try_from(dv).unwrap_or(128);
        let m_empty = backend.cast_bf16(&backend.zeros_f32(&[1, 0, key_dim, key_dim])?)?;
        let u_empty = backend.cast_bf16(&backend.zeros_f32(&[1, 0, val_dim, key_dim])?)?;
        return Ok(Some(GdnAffineInt8 {
            active_v_heads: Vec::new(),
            m_active: m_empty,
            u_active: u_empty,
        }));
    }
    let m_active: Tensor = shard.take(&format!("{prefix}.m"))?;
    let u_active: Tensor = shard.take(&format!("{prefix}.u"))?;
    Ok(Some(GdnAffineInt8 {
        active_v_heads: heads.clone(),
        m_active,
        u_active,
    }))
}

fn save_qsa_layer(shard: &mut SafetensorsShard, idx: usize, layer: &QsaLayerChunk) -> QsaLayerMeta {
    match layer.compressed.as_ref() {
        Some(QsaCompressed::RopeSplitTq4(r)) => {
            insert_qint8(shard, &format!("qsa.{idx}.kr"), &r.k_rope_int8);
            insert_tq4(shard, &format!("qsa.{idx}.kn"), &r.k_nope_tq4);
            insert_tq4(shard, &format!("qsa.{idx}.v"), &r.values_tq4);
            insert_qint8(shard, &format!("qsa.{idx}.idx"), &r.raw_index_keys_int8);
            QsaLayerMeta {
                compressed: true,
                rope_split_tq4: true,
                rotary_dim: r.rotary_dim,
            }
        }
        Some(QsaCompressed::Int8(c)) => {
            insert_qint8(shard, &format!("qsa.{idx}.k"), &c.pre_rope_k_int8);
            insert_qint8(shard, &format!("qsa.{idx}.v"), &c.values_int8);
            insert_qint8(shard, &format!("qsa.{idx}.idx"), &c.raw_index_keys_int8);
            QsaLayerMeta {
                compressed: true,
                rope_split_tq4: false,
                rotary_dim: c.rotary_dim,
            }
        }
        None => {
            shard.insert(&format!("qsa.{idx}.k"), &layer.pre_rope_k);
            shard.insert(&format!("qsa.{idx}.v"), &layer.values);
            shard.insert(&format!("qsa.{idx}.idx"), &layer.raw_index_keys);
            QsaLayerMeta {
                compressed: false,
                rope_split_tq4: false,
                rotary_dim: 64,
            }
        }
    }
}

fn load_qsa_layer(
    backend: &MlxBackend,
    shard: &mut SafetensorsShard,
    idx: usize,
    meta: &QsaLayerMeta,
) -> Result<QsaLayerChunk, KvError> {
    if meta.compressed {
        let tiny = backend.zeros_f32(&[1])?;
        let compressed = if meta.rope_split_tq4 {
            QsaCompressed::RopeSplitTq4(RopeSplitTq4Payload {
                k_rope_int8: take_qint8(shard, &format!("qsa.{idx}.kr"))?,
                k_nope_tq4: take_tq4(shard, &format!("qsa.{idx}.kn"))?,
                values_tq4: take_tq4(shard, &format!("qsa.{idx}.v"))?,
                raw_index_keys_int8: take_qint8(shard, &format!("qsa.{idx}.idx"))?,
                rotary_dim: meta.rotary_dim,
            })
        } else {
            QsaCompressed::Int8(CompressedQsaPayload {
                pre_rope_k_int8: take_qint8(shard, &format!("qsa.{idx}.k"))?,
                values_int8: take_qint8(shard, &format!("qsa.{idx}.v"))?,
                raw_index_keys_int8: take_qint8(shard, &format!("qsa.{idx}.idx"))?,
                rotary_dim: meta.rotary_dim,
            })
        };
        Ok(QsaLayerChunk {
            pre_rope_k: tiny.clone(),
            values: tiny.clone(),
            raw_index_keys: tiny,
            compressed: Some(compressed),
        })
    } else {
        Ok(QsaLayerChunk {
            pre_rope_k: shard.take(&format!("qsa.{idx}.k"))?,
            values: shard.take(&format!("qsa.{idx}.v"))?,
            raw_index_keys: shard.take(&format!("qsa.{idx}.idx"))?,
            compressed: None,
        })
    }
}

fn insert_qint8(shard: &mut SafetensorsShard, prefix: &str, q: &QuantizedInt8) {
    shard.insert(&format!("{prefix}.q"), &q.data);
    shard.insert(&format!("{prefix}.s"), &q.scales);
}

fn take_qint8(shard: &mut SafetensorsShard, prefix: &str) -> Result<QuantizedInt8, KvError> {
    Ok(QuantizedInt8 {
        data: shard.take(&format!("{prefix}.q"))?,
        scales: shard.take(&format!("{prefix}.s"))?,
    })
}

fn insert_tq4(shard: &mut SafetensorsShard, prefix: &str, tq: &Tq4Tensor) {
    shard.insert(&format!("{prefix}.c"), &tq.codes);
    shard.insert(&format!("{prefix}.s"), &tq.scales);
}

fn take_tq4(shard: &mut SafetensorsShard, prefix: &str) -> Result<Tq4Tensor, KvError> {
    Ok(Tq4Tensor {
        codes: shard.take(&format!("{prefix}.c"))?,
        scales: shard.take(&format!("{prefix}.s"))?,
    })
}
