//! `M5S1` binary page-aligned on-disk format for Mistral 5 (`NemoChonk`) NVMe prefix & HYPIC cache.
//!
//! Layout on disk (every section 4096-byte aligned for zero-copy friendly I/O):
//! - `[0..512]` fixed header with independent BLAKE3 digests for:
//!   - header bytes `[0..304]` (`header_blake3`)
//!   - DSA KV + indexer payload (`kv_idx_blake3`)
//!   - 32-layer GDP recurrent/conv snapshot (`gdp_blake3`)
//!   - optional HYPIC-M5 GDP affine transition payload (`hypic_blake3`)
//! - `[512..4096]` zero padding
//! - `[4096..]` 4K-aligned `kv_bytes`, `idx_bytes`, `gdp_bytes`, `hypic_bytes`
//!
//! Separate per-section BLAKE3 hashes allow 500K cold restore to read ONLY `kv + idx` on
//! intermediate chunks (skipping 27.1 MiB intermediate GDP snapshots) while still cryptographically
//! verifying every single byte read from SSD.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::{KvError, PageId};

/// 4-byte file magic for Mistral 5 NVMe cache chunks.
pub const M5S1_MAGIC: [u8; 4] = *b"M5S1";
/// Current binary header version.
pub const M5S1_VERSION: u32 = 1;
/// Header size in bytes (padded to `M5S1_ALIGN` on disk).
pub const M5S1_HEADER_BYTES: usize = 512;
/// Page alignment for every binary section on disk.
pub const M5S1_ALIGN: u64 = 4096;

/// Flag bit: chunk contains MTP DSA KV + indexer rows aligned to trunk tokens.
pub const M5S1_FLAG_HAS_MTP: u32 = 1 << 0;
/// Flag bit: chunk contains the 32-layer GDP recurrent + conv + hidden boundary snapshot.
pub const M5S1_FLAG_HAS_GDP: u32 = 1 << 1;
/// Flag bit: chunk contains a HYPIC-M5 GDP H=3 affine transition block.
pub const M5S1_FLAG_HAS_HYPIC: u32 = 1 << 2;

/// Selects which 4K-aligned sections to load and BLAKE3-verify from an `M5S1` chunk file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct M5SectionMask {
    /// Load and verify `kv_bytes` + `idx_bytes`.
    pub kv_idx: bool,
    /// Load and verify `gdp_bytes` (only needed on the final restored prefix chunk).
    pub gdp: bool,
    /// Load and verify `hypic_bytes` (needed for HYPIC-M5 mid-edit affine composition).
    pub hypic: bool,
}

impl M5SectionMask {
    /// Loads KV + indexer only (fast path for intermediate chunks in a long prefix chain).
    pub const KV_ONLY: Self = Self {
        kv_idx: true,
        gdp: false,
        hypic: false,
    };

    /// Loads KV + indexer + GDP boundary snapshot (final chunk of a restored prefix).
    pub const KV_AND_GDP: Self = Self {
        kv_idx: true,
        gdp: true,
        hypic: false,
    };

    /// Loads KV + indexer + HYPIC-M5 affine transition block.
    pub const KV_AND_HYPIC: Self = Self {
        kv_idx: true,
        gdp: false,
        hypic: true,
    };

    /// Loads all sections present in the chunk.
    pub const ALL: Self = Self {
        kv_idx: true,
        gdp: true,
        hypic: true,
    };
}

/// Parsed metadata from an `M5S1` 512-byte chunk header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct M5ChunkMeta {
    /// Bitmask of `M5S1_FLAG_*`.
    pub flags: u32,
    /// KV quantization mode (`0 = FP8`, `1 = TQ4`).
    pub kv_mode: u32,
    /// Starting token position of this chunk within its original prompt.
    pub tok_start: u32,
    /// Number of tokens covered by this chunk.
    pub tok_len: u32,
    /// Number of DSA layers (excluding MTP).
    pub num_dsa_layers: u32,
    /// Number of GDP layers.
    pub num_gdp_layers: u32,
    /// Bytes per DSA KV row (per layer, per token).
    pub dsa_kv_row_bytes: u32,
    /// Bytes per DSA indexer row (per layer, per token).
    pub dsa_idx_row_bytes: u32,
    /// BLAKE3 fingerprint of model weights/config + `kv_mode` + `expert_format`.
    pub model_fingerprint: [u8; 32],
    /// Chained prefix BLAKE3 hash covering tokens `0 .. tok_start + tok_len`.
    pub prefix_hash: [u8; 32],
    /// Position-independent BLAKE3 hash of this chunk's own tokens.
    pub content_hash: [u8; 32],
    /// Byte length of the DSA (+ MTP) KV section.
    pub kv_len: u64,
    /// Byte length of the DSA (+ MTP) indexer section.
    pub idx_len: u64,
    /// Byte length of the GDP boundary snapshot section.
    pub gdp_len: u64,
    /// Byte length of the HYPIC-M5 affine transition section.
    pub hypic_len: u64,
    /// BLAKE3 digest of `kv_bytes || idx_bytes`.
    pub kv_idx_blake3: [u8; 32],
    /// BLAKE3 digest of `gdp_bytes`.
    pub gdp_blake3: [u8; 32],
    /// BLAKE3 digest of `hypic_bytes`.
    pub hypic_blake3: [u8; 32],
    /// Rolling 64-bit hash of the first 32 tokens of this chunk (for variable-length HYPIC-M5 lookup).
    pub anchor32_hash: u64,
}

impl M5ChunkMeta {
    /// Returns whether MTP DSA KV rows are stored inside this chunk.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        (self.flags & M5S1_FLAG_HAS_MTP) != 0
    }

    /// Returns whether a 32-layer GDP boundary snapshot is stored inside this chunk.
    #[must_use]
    pub const fn has_gdp(&self) -> bool {
        (self.flags & M5S1_FLAG_HAS_GDP) != 0 && self.gdp_len > 0
    }

    /// Returns whether a HYPIC-M5 GDP affine transition is stored inside this chunk.
    #[must_use]
    pub const fn has_hypic(&self) -> bool {
        (self.flags & M5S1_FLAG_HAS_HYPIC) != 0 && self.hypic_len > 0
    }
}

/// Complete in-memory `M5S1` chunk record ready to serialize or apply to a Metal slot.
#[derive(Debug, Clone)]
pub struct M5ChunkRecord {
    /// Header metadata (digests are automatically recomputed during serialization).
    pub meta: M5ChunkMeta,
    /// Raw DSA (+ optional MTP) KV cache bytes.
    pub kv_bytes: Vec<u8>,
    /// Raw DSA (+ optional MTP) indexer bytes.
    pub idx_bytes: Vec<u8>,
    /// Optional 32-layer GDP recurrent + conv + hidden snapshot bytes (`27.10 MiB`).
    pub gdp_bytes: Vec<u8>,
    /// Optional HYPIC-M5 GDP affine transition bytes.
    pub hypic_bytes: Vec<u8>,
}

const fn align_up(v: u64) -> u64 {
    (v + M5S1_ALIGN - 1) & !(M5S1_ALIGN - 1)
}

const fn checked_align_up(v: u64) -> Option<u64> {
    match v.checked_add(M5S1_ALIGN - 1) {
        Some(x) => Some(x & !(M5S1_ALIGN - 1)),
        None => None,
    }
}

fn page_id_from_hash(hash: &[u8; 32]) -> PageId {
    let mut lo = [0u8; 8];
    lo.copy_from_slice(&hash[..8]);
    PageId(u64::from_le_bytes(lo))
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(buf: &[u8], off: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&buf[off..off + 4]);
    u32::from_le_bytes(b)
}

fn get_u64(buf: &[u8], off: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[off..off + 8]);
    u64::from_le_bytes(b)
}

fn get_hash32(buf: &[u8], off: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&buf[off..off + 32]);
    out
}

fn compute_kv_idx_hash(kv: &[u8], idx: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(kv);
    h.update(idx);
    *h.finalize().as_bytes()
}

/// Serializes an [`M5ChunkRecord`] to any [`Write`] sink with 4K alignment and fresh BLAKE3 digests.
/// Returns total bytes written on disk.
pub fn encode_m5s1_to_writer<W: Write>(rec: &M5ChunkRecord, w: &mut W) -> Result<u64, KvError> {
    let kv_len = u64::try_from(rec.kv_bytes.len()).unwrap_or(0);
    let idx_len = u64::try_from(rec.idx_bytes.len()).unwrap_or(0);
    let gdp_len = u64::try_from(rec.gdp_bytes.len()).unwrap_or(0);
    let hypic_len = u64::try_from(rec.hypic_bytes.len()).unwrap_or(0);

    let mut flags = rec.meta.flags & M5S1_FLAG_HAS_MTP;
    if !rec.gdp_bytes.is_empty() {
        flags |= M5S1_FLAG_HAS_GDP;
    }
    if !rec.hypic_bytes.is_empty() {
        flags |= M5S1_FLAG_HAS_HYPIC;
    }

    let kv_idx_hash = compute_kv_idx_hash(&rec.kv_bytes, &rec.idx_bytes);
    let gdp_hash = *blake3::hash(&rec.gdp_bytes).as_bytes();
    let hypic_hash = *blake3::hash(&rec.hypic_bytes).as_bytes();

    let mut hdr = [0u8; M5S1_HEADER_BYTES];
    hdr[0..4].copy_from_slice(&M5S1_MAGIC);
    put_u32(&mut hdr, 4, M5S1_VERSION);
    put_u32(&mut hdr, 8, flags);
    put_u32(&mut hdr, 12, rec.meta.kv_mode);
    put_u32(&mut hdr, 16, rec.meta.tok_start);
    put_u32(&mut hdr, 20, rec.meta.tok_len);
    put_u32(&mut hdr, 24, rec.meta.num_dsa_layers);
    put_u32(&mut hdr, 28, rec.meta.num_gdp_layers);
    put_u32(&mut hdr, 32, rec.meta.dsa_kv_row_bytes);
    put_u32(&mut hdr, 36, rec.meta.dsa_idx_row_bytes);
    hdr[40..72].copy_from_slice(&rec.meta.model_fingerprint);
    hdr[72..104].copy_from_slice(&rec.meta.prefix_hash);
    hdr[104..136].copy_from_slice(&rec.meta.content_hash);
    put_u64(&mut hdr, 136, kv_len);
    put_u64(&mut hdr, 144, idx_len);
    put_u64(&mut hdr, 152, gdp_len);
    put_u64(&mut hdr, 160, hypic_len);
    hdr[168..200].copy_from_slice(&kv_idx_hash);
    hdr[200..232].copy_from_slice(&gdp_hash);
    hdr[232..264].copy_from_slice(&hypic_hash);
    put_u64(&mut hdr, 264, rec.meta.anchor32_hash);
    let hdr_hash = *blake3::hash(&hdr[..272]).as_bytes();
    hdr[272..304].copy_from_slice(&hdr_hash);

    let zeros = [0u8; 4096];
    let io_map = |e: std::io::Error| KvError::Io(e.to_string());
    w.write_all(&hdr).map_err(io_map)?;
    let hdr_pad = usize::try_from(M5S1_ALIGN).unwrap_or(4096) - M5S1_HEADER_BYTES;
    w.write_all(&zeros[..hdr_pad]).map_err(io_map)?;
    let mut written = M5S1_ALIGN;

    let sections: [&[u8]; 4] = [
        &rec.kv_bytes,
        &rec.idx_bytes,
        &rec.gdp_bytes,
        &rec.hypic_bytes,
    ];
    for (i, sec) in sections.iter().enumerate() {
        if !sec.is_empty() {
            w.write_all(sec).map_err(io_map)?;
            let sec_len = u64::try_from(sec.len()).unwrap_or(0);
            written += sec_len;
            if i + 1 < sections.len() {
                let aligned = align_up(written);
                let pad = usize::try_from(aligned - written).unwrap_or(0);
                if pad > 0 {
                    w.write_all(&zeros[..pad]).map_err(io_map)?;
                    written = aligned;
                }
            }
        }
    }
    Ok(written)
}

/// Parses and BLAKE3-verifies an `M5S1` 512-byte header from raw bytes.
pub fn parse_m5s1_header(hdr: &[u8; M5S1_HEADER_BYTES]) -> Result<M5ChunkMeta, KvError> {
    if hdr[0..4] != M5S1_MAGIC {
        return Err(KvError::CorruptedPage {
            page: PageId(0),
            reason: "invalid M5S1 magic".into(),
        });
    }
    let version = get_u32(hdr, 4);
    if version != M5S1_VERSION {
        return Err(KvError::CorruptedPage {
            page: PageId(0),
            reason: format!("unsupported M5S1 version {version}"),
        });
    }
    let prefix_hash = get_hash32(hdr, 72);
    let expected_hdr_hash = get_hash32(hdr, 272);
    let actual_hdr_hash = *blake3::hash(&hdr[..272]).as_bytes();
    if actual_hdr_hash != expected_hdr_hash {
        return Err(KvError::CorruptedPage {
            page: page_id_from_hash(&prefix_hash),
            reason: "M5S1 header BLAKE3 mismatch".into(),
        });
    }
    Ok(M5ChunkMeta {
        flags: get_u32(hdr, 8),
        kv_mode: get_u32(hdr, 12),
        tok_start: get_u32(hdr, 16),
        tok_len: get_u32(hdr, 20),
        num_dsa_layers: get_u32(hdr, 24),
        num_gdp_layers: get_u32(hdr, 28),
        dsa_kv_row_bytes: get_u32(hdr, 32),
        dsa_idx_row_bytes: get_u32(hdr, 36),
        model_fingerprint: get_hash32(hdr, 40),
        prefix_hash,
        content_hash: get_hash32(hdr, 104),
        kv_len: get_u64(hdr, 136),
        idx_len: get_u64(hdr, 144),
        gdp_len: get_u64(hdr, 152),
        hypic_len: get_u64(hdr, 160),
        kv_idx_blake3: get_hash32(hdr, 168),
        gdp_blake3: get_hash32(hdr, 200),
        hypic_blake3: get_hash32(hdr, 232),
        anchor32_hash: get_u64(hdr, 264),
    })
}

/// Reads and verifies ONLY the 512-byte `M5S1` header from `path` (fast boot indexing).
pub fn read_m5s1_header(path: &Path) -> Result<M5ChunkMeta, KvError> {
    let mut f = File::open(path).map_err(|e| KvError::Io(e.to_string()))?;
    let mut hdr = [0u8; M5S1_HEADER_BYTES];
    f.read_exact(&mut hdr)
        .map_err(|e| KvError::Io(format!("{}: {e}", path.display())))?;
    parse_m5s1_header(&hdr)
}

fn read_exact_at(
    f: &mut File,
    offset: u64,
    len: u64,
    file_len: u64,
    page: PageId,
) -> Result<Vec<u8>, KvError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if offset.checked_add(len).is_none_or(|end| end > file_len) {
        return Err(KvError::CorruptedPage {
            page,
            reason: "M5S1 section exceeds file length".into(),
        });
    }
    let cap = usize::try_from(len).map_err(|_| KvError::CorruptedPage {
        page,
        reason: "M5S1 section exceeds address space".into(),
    })?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| KvError::Io(e.to_string()))?;
    let mut buf = vec![0u8; cap];
    f.read_exact(&mut buf).map_err(|e| KvError::CorruptedPage {
        page,
        reason: format!("truncated M5S1 section: {e}"),
    })?;
    Ok(buf)
}

/// Reads and cryptographically verifies requested sections of an `M5S1` chunk file.
pub fn read_m5s1_file(
    path: &Path,
    expected_fingerprint: &[u8; 32],
    mask: M5SectionMask,
) -> Result<M5ChunkRecord, KvError> {
    let mut f = File::open(path).map_err(|e| KvError::Io(e.to_string()))?;
    let file_len = f.metadata().map_err(|e| KvError::Io(e.to_string()))?.len();
    let mut hdr = [0u8; M5S1_HEADER_BYTES];
    f.read_exact(&mut hdr)
        .map_err(|e| KvError::Io(format!("{}: {e}", path.display())))?;
    let meta = parse_m5s1_header(&hdr)?;
    let page = page_id_from_hash(&meta.prefix_hash);
    if &meta.model_fingerprint != expected_fingerprint {
        return Err(KvError::CorruptedPage {
            page,
            reason: "M5S1 model fingerprint mismatch".into(),
        });
    }

    let overflow = || KvError::CorruptedPage {
        page,
        reason: "M5S1 section offset overflow".into(),
    };
    let kv_off = M5S1_ALIGN;
    let idx_off = if meta.kv_len > 0 {
        kv_off
            .checked_add(meta.kv_len)
            .and_then(checked_align_up)
            .ok_or_else(overflow)?
    } else {
        kv_off
    };
    let gdp_off = if meta.idx_len > 0 {
        idx_off
            .checked_add(meta.idx_len)
            .and_then(checked_align_up)
            .ok_or_else(overflow)?
    } else {
        idx_off
    };
    let hypic_off = if meta.gdp_len > 0 {
        gdp_off
            .checked_add(meta.gdp_len)
            .and_then(checked_align_up)
            .ok_or_else(overflow)?
    } else {
        gdp_off
    };

    let (kv_bytes, idx_bytes) = if mask.kv_idx {
        let kv = read_exact_at(&mut f, kv_off, meta.kv_len, file_len, page)?;
        let idx = read_exact_at(&mut f, idx_off, meta.idx_len, file_len, page)?;
        if compute_kv_idx_hash(&kv, &idx) != meta.kv_idx_blake3 {
            return Err(KvError::CorruptedPage {
                page,
                reason: "M5S1 KV+indexer BLAKE3 mismatch".into(),
            });
        }
        (kv, idx)
    } else {
        (Vec::new(), Vec::new())
    };

    let gdp_bytes = if mask.gdp && meta.gdp_len > 0 {
        let gdp = read_exact_at(&mut f, gdp_off, meta.gdp_len, file_len, page)?;
        if *blake3::hash(&gdp).as_bytes() != meta.gdp_blake3 {
            return Err(KvError::CorruptedPage {
                page,
                reason: "M5S1 GDP snapshot BLAKE3 mismatch".into(),
            });
        }
        gdp
    } else {
        Vec::new()
    };

    let hypic_bytes = if mask.hypic && meta.hypic_len > 0 {
        let hypic = read_exact_at(&mut f, hypic_off, meta.hypic_len, file_len, page)?;
        if *blake3::hash(&hypic).as_bytes() != meta.hypic_blake3 {
            return Err(KvError::CorruptedPage {
                page,
                reason: "M5S1 HYPIC payload BLAKE3 mismatch".into(),
            });
        }
        hypic
    } else {
        Vec::new()
    };

    Ok(M5ChunkRecord {
        meta,
        kv_bytes,
        idx_bytes,
        gdp_bytes,
        hypic_bytes,
    })
}

/// Formats a 32-byte BLAKE3 hash as lowercase 64-char hex.
#[must_use]
pub fn hash32_to_hex(hash: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in hash {
        out.push(char::from(HEX[(b >> 4) as usize]));
        out.push(char::from(HEX[(b & 0x0f) as usize]));
    }
    out
}
