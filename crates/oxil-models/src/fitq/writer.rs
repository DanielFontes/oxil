//! Streaming `O(1)`-RAM single-file FITQ v1.0 container writer (strict §3-§5 & §11.1 compliance).
//!
//! Uses a two-phase pre-declared `pwrite` architecture:
//! 1. Declare all tensor metadata (`BTreeMap`-ordered), validating every schema invariant matching
//!    `FitqFile::open`, computing exact 64-byte aligned part spans and exact fixed-width header
//!    size `H` before writing any weights.
//! 2. Stream encoded tensor payloads in ANY order directly to their final file offsets via
//!    `FileExt::write_all_at`, verifying exact lengths and every §11.1 invariant BEFORE touching
//!    disk, while accumulating per-tensor SHA-256 digests on the fly.
//! 3. Finalize `weights_sha256` and header `signature`, write the minimally padded header at
//!    offset `0`, sync, and atomically rename `.fitq.tmp` -> `.fitq`.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::ModelError;
use crate::fitq::container::{
    FITQ_CONTAINER_VERSION, FITQ_MAGIC, FitqNames, FitqPartSpan, FitqTensorKind,
};
use crate::fitq::container_validate::{align64, expected_part_sizes};
use crate::fitq::sha256::{Sha256, hex_lower};
use crate::fitq::writer_schema::{
    build_root_json, build_tensors_json, sort_json_value, validate_declared_schema,
    validate_part_values,
};

pub(super) struct DeclaredTensor {
    pub(super) layer: i64,
    pub(super) role: String,
    pub(super) shape: Vec<usize>,
    pub(super) kind: FitqTensorKind,
    pub(super) spans: BTreeMap<String, FitqPartSpan>,
    pub(super) written_sha256: Option<String>,
}

/// Phase-1 schema builder that declares all tensors and opens a streaming [`FitqStreamWriter`].
pub struct FitqWriterBuilder {
    names: FitqNames,
    drafter: Option<Value>,
    source_files: BTreeMap<String, (u64, String)>,
    tensors: BTreeMap<String, DeclaredTensor>,
}

impl FitqWriterBuilder {
    /// Starts building a new FITQ v1.0 container with mandatory 4-key `meta.names` (§4.2.3).
    #[must_use]
    pub const fn new(names: FitqNames) -> Self {
        Self {
            names,
            drafter: None,
            source_files: BTreeMap::new(),
            tensors: BTreeMap::new(),
        }
    }

    /// Attaches optional `meta.drafter` pairing metadata (§4.2.4), recursively sorting JSON keys.
    pub fn set_drafter(&mut self, drafter: Value) {
        self.drafter = Some(sort_json_value(drafter));
    }

    /// Hashes and records a companion file in `folder` under `meta.source_files` (§4.2.1).
    pub fn add_source_file(&mut self, folder: &Path, filename: &str) -> Result<(), ModelError> {
        if filename.is_empty()
            || filename == "."
            || filename == ".."
            || filename.eq_ignore_ascii_case(".fitq")
            || Path::new(filename)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("fitq"))
            || !filename
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        {
            return Err(ModelError::UnsupportedFormat(format!(
                "invalid FITQ source_files filename {filename:?}"
            )));
        }
        let path = folder.join(filename);
        let meta = fs::metadata(&path).map_err(|source| ModelError::ConfigIo {
            path: path.clone(),
            source,
        })?;
        if !meta.is_file() {
            return Err(ModelError::UnsupportedFormat(format!(
                "FITQ source_files entry {filename:?} is not a regular file"
            )));
        }
        let mut file = File::open(&path).map_err(|source| ModelError::ConfigIo {
            path: path.clone(),
            source,
        })?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        let mut total_bytes = 0u64;
        loop {
            let n = file.read(&mut buf).map_err(|source| ModelError::ConfigIo {
                path: path.clone(),
                source,
            })?;
            if n == 0 {
                break;
            }
            total_bytes = total_bytes
                .checked_add(n as u64)
                .ok_or_else(|| ModelError::InvalidShape("source file size overflow".into()))?;
            hasher.update(&buf[..n]);
        }
        self.source_files.insert(
            filename.to_owned(),
            (total_bytes, hex_lower(&hasher.finalize())),
        );
        Ok(())
    }

    /// Declares a tensor record (`packed`, `plain8`, `int8row`, `packedrow`, `exact`, or `signs`),
    /// enforcing every FITQ v1.0 §4.3/§5 schema invariant upfront.
    pub fn declare_tensor(
        &mut self,
        name: impl Into<String>,
        layer: i64,
        role: impl Into<String>,
        shape: Vec<usize>,
        kind: FitqTensorKind,
    ) -> Result<(), ModelError> {
        let name = name.into();
        let role = role.into();
        if name.is_empty() || role.is_empty() {
            return Err(ModelError::InvalidShape(
                "FITQ tensor name and role must be non-empty".into(),
            ));
        }
        if self.tensors.contains_key(&name) {
            return Err(ModelError::UnsupportedFormat(format!(
                "duplicate FITQ tensor declaration {name:?}"
            )));
        }
        validate_declared_schema(&name, &shape, &kind)?;
        let _ = expected_part_sizes(&kind, &shape)?;
        self.tensors.insert(
            name,
            DeclaredTensor {
                layer,
                role,
                shape,
                kind,
                spans: BTreeMap::new(),
                written_sha256: None,
            },
        );
        Ok(())
    }

    /// Validates names and `sign_in` links, computes exact 64B-aligned offsets and header size `H`,
    /// creates `<output_path>.tmp`, and returns a streaming [`FitqStreamWriter`].
    pub fn begin_stream(mut self, output_path: &Path) -> Result<FitqStreamWriter, ModelError> {
        if self.names.embedding.is_empty()
            || self.names.experts.is_empty()
            || self.names.head.is_empty()
            || self.names.layers.is_empty()
        {
            return Err(ModelError::InvalidShape(
                "FITQ meta.names fields (embedding, experts, head, layers) must be non-empty"
                    .into(),
            ));
        }
        if self.tensors.is_empty() {
            return Err(ModelError::UnsupportedFormat(
                "FITQ container must declare at least one tensor".into(),
            ));
        }
        self.validate_sign_refs()?;

        let mut cur_off = 0usize;
        let mut first = true;
        for rec in self.tensors.values_mut() {
            let mut parts: BTreeMap<String, usize> = BTreeMap::new();
            for (pn, nb) in expected_part_sizes(&rec.kind, &rec.shape)? {
                parts.insert(pn.to_owned(), nb);
            }
            rec.spans.clear();
            for (pn, nb) in parts {
                let off = if first { 0 } else { align64(cur_off)? };
                first = false;
                rec.spans.insert(
                    pn,
                    FitqPartSpan {
                        offset: off,
                        nbytes: nb,
                    },
                );
                cur_off = off.checked_add(nb).ok_or_else(|| {
                    ModelError::InvalidShape("FITQ payload offset overflow".into())
                })?;
            }
        }
        let payload_len = cur_off;

        let zero64 = "0".repeat(64);
        let placeholder_sha: BTreeMap<String, String> = self
            .tensors
            .keys()
            .map(|k| (k.clone(), zero64.clone()))
            .collect();
        let placeholder_root = build_root_json(
            &self.names,
            self.drafter.as_ref(),
            &self.source_files,
            &self.tensors,
            &placeholder_sha,
            &zero64,
            &zero64,
        );
        let placeholder_len = serde_json::to_vec(&placeholder_root)
            .map_err(|e| ModelError::UnsupportedFormat(format!("FITQ header json: {e}")))?
            .len();
        let header_end = 16usize
            .checked_add(placeholder_len)
            .ok_or_else(|| ModelError::InvalidShape("FITQ header size overflow".into()))?;
        let header_len = align64(header_end)? - 16;
        let total_file_len = 16usize
            .checked_add(header_len)
            .and_then(|v| v.checked_add(payload_len))
            .ok_or_else(|| ModelError::InvalidShape("FITQ file size overflow".into()))?;

        let tmp_path = tmp_path_for(output_path);
        if let Some(parent) = tmp_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| ModelError::ConfigIo {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&tmp_path)
            .map_err(|source| ModelError::ConfigIo {
                path: tmp_path.clone(),
                source,
            })?;
        file.set_len(total_file_len as u64)
            .map_err(|source| ModelError::ConfigIo {
                path: tmp_path.clone(),
                source,
            })?;

        Ok(FitqStreamWriter {
            output_path: output_path.to_path_buf(),
            tmp_path,
            file: Some(file),
            names: self.names,
            drafter: self.drafter,
            source_files: self.source_files,
            tensors: self.tensors,
            header_len,
            placeholder_len,
            committed: false,
        })
    }

    fn validate_sign_refs(&self) -> Result<(), ModelError> {
        for (name, rec) in &self.tensors {
            let (rot_in, sign_in, cols) = match &rec.kind {
                FitqTensorKind::Packed {
                    rot_in, sign_in, ..
                }
                | FitqTensorKind::Plain8 {
                    rot_in, sign_in, ..
                } => (
                    *rot_in,
                    sign_in.as_deref(),
                    rec.shape.get(1).copied().unwrap_or(0),
                ),
                _ => continue,
            };
            if rot_in == 1 && sign_in.is_some() {
                return Err(ModelError::InvalidShape(format!(
                    "{name}: sign_in must be None when rot_in == 1"
                )));
            }
            if rot_in > 1 {
                let sname = sign_in.ok_or_else(|| {
                    ModelError::InvalidShape(format!("{name}: rot_in={rot_in} requires sign_in"))
                })?;
                let srec = self.tensors.get(sname).ok_or_else(|| {
                    ModelError::InvalidShape(format!("{name}: missing sign_in record {sname:?}"))
                })?;
                let FitqTensorKind::Signs { n, block } = srec.kind else {
                    return Err(ModelError::InvalidShape(format!(
                        "{name}: sign_in {sname:?} is not kind `signs`"
                    )));
                };
                if n != cols || block != rot_in {
                    return Err(ModelError::InvalidShape(format!(
                        "{name}: sign_in {sname:?} (n={n}, block={block}) != (cols={cols}, rot_in={rot_in})"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Phase-2 streaming FITQ v1.0 payload writer (writes parts directly via `pwrite` in any order).
pub struct FitqStreamWriter {
    output_path: PathBuf,
    tmp_path: PathBuf,
    file: Option<File>,
    names: FitqNames,
    drafter: Option<Value>,
    source_files: BTreeMap<String, (u64, String)>,
    tensors: BTreeMap<String, DeclaredTensor>,
    header_len: usize,
    placeholder_len: usize,
    committed: bool,
}

impl Drop for FitqStreamWriter {
    fn drop(&mut self) {
        self.file = None;
        if !self.committed {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

impl FitqStreamWriter {
    /// Streams all parts of one declared tensor directly to their final 64B-aligned file offsets,
    /// verifying exact part presence, byte lengths, and §11.1 invariants BEFORE touching disk.
    pub fn write_tensor_parts(
        &mut self,
        name: &str,
        parts: &BTreeMap<&str, &[u8]>,
    ) -> Result<(), ModelError> {
        let rec = self
            .tensors
            .get_mut(name)
            .ok_or_else(|| ModelError::MissingWeight(format!("undeclared FITQ tensor {name:?}")))?;
        if rec.written_sha256.is_some() {
            return Err(ModelError::UnsupportedFormat(format!(
                "FITQ tensor {name:?} was already written"
            )));
        }
        if parts.len() != rec.spans.len() {
            return Err(ModelError::InvalidShape(format!(
                "{name}: expected {} parts, got {}",
                rec.spans.len(),
                parts.len()
            )));
        }
        // Validate every part's existence and exact byte length BEFORE §11.1 checks or disk writes.
        let mut verified: Vec<(&[u8], usize)> = Vec::with_capacity(rec.spans.len());
        let payload_base = 16usize
            .checked_add(self.header_len)
            .ok_or_else(|| ModelError::InvalidShape("payload base overflow".into()))?;
        for (pn, span) in &rec.spans {
            let bytes = *parts.get(pn.as_str()).ok_or_else(|| {
                ModelError::InvalidShape(format!("{name}: missing required part {pn:?}"))
            })?;
            if bytes.len() != span.nbytes {
                return Err(ModelError::InvalidShape(format!(
                    "{name}.{pn}: expected {} bytes, got {}",
                    span.nbytes,
                    bytes.len()
                )));
            }
            let file_off = payload_base
                .checked_add(span.offset)
                .ok_or_else(|| ModelError::InvalidShape("part file offset overflow".into()))?;
            verified.push((bytes, file_off));
        }
        validate_part_values(name, &rec.kind, &rec.shape, parts)?;

        let file = self
            .file
            .as_ref()
            .ok_or_else(|| ModelError::UnsupportedFormat("FITQ stream already closed".into()))?;
        let mut th = Sha256::new();
        for (bytes, file_off) in verified {
            th.update(bytes);
            file.write_all_at(bytes, file_off as u64)
                .map_err(|source| ModelError::ConfigIo {
                    path: self.tmp_path.clone(),
                    source,
                })?;
        }
        rec.written_sha256 = Some(hex_lower(&th.finalize()));
        Ok(())
    }

    /// Computes `weights_sha256` & `signature`, writes the padded FITQ v1.0 header, syncs, and
    /// atomically commits the final `.fitq` file.
    pub fn finish(mut self) -> Result<PathBuf, ModelError> {
        let mut tensor_sha = BTreeMap::new();
        for (name, rec) in &self.tensors {
            let sha = rec.written_sha256.clone().ok_or_else(|| {
                ModelError::UnsupportedFormat(format!("FITQ tensor {name:?} was never written"))
            })?;
            tensor_sha.insert(name.clone(), sha);
        }

        let tensors_json = build_tensors_json(&self.tensors);
        let ts_val: Map<String, Value> = tensor_sha
            .iter()
            .map(|(k, v)| (k.clone(), Value::String(v.clone())))
            .collect();
        let sha_map_bytes = serde_json::to_vec(&Value::Object(ts_val))
            .map_err(|e| ModelError::UnsupportedFormat(format!("tensor_sha256 json: {e}")))?;
        let tensors_bytes = serde_json::to_vec(&Value::Object(tensors_json))
            .map_err(|e| ModelError::UnsupportedFormat(format!("tensors json: {e}")))?;
        let mut wh = Sha256::new();
        wh.update(b"{\"tensor_sha256\":");
        wh.update(&sha_map_bytes);
        wh.update(b",\"tensors\":");
        wh.update(&tensors_bytes);
        wh.update(b"}");
        let weights_sha = hex_lower(&wh.finalize());

        let zero64 = "0".repeat(64);
        let zero_root = build_root_json(
            &self.names,
            self.drafter.as_ref(),
            &self.source_files,
            &self.tensors,
            &tensor_sha,
            &weights_sha,
            &zero64,
        );
        let zero_text = serde_json::to_vec(&zero_root)
            .map_err(|e| ModelError::UnsupportedFormat(format!("zero header json: {e}")))?;
        if zero_text.len() != self.placeholder_len {
            return Err(ModelError::InvalidShape(format!(
                "FITQ header length drift: {} != {}",
                zero_text.len(),
                self.placeholder_len
            )));
        }
        let mut sh = Sha256::new();
        sh.update(&zero_text);
        let sig = hex_lower(&sh.finalize());

        let final_root = build_root_json(
            &self.names,
            self.drafter.as_ref(),
            &self.source_files,
            &self.tensors,
            &tensor_sha,
            &weights_sha,
            &sig,
        );
        let mut hdr_bytes = serde_json::to_vec(&final_root)
            .map_err(|e| ModelError::UnsupportedFormat(format!("final header json: {e}")))?;
        if hdr_bytes.len() != self.placeholder_len {
            return Err(ModelError::InvalidShape(
                "FITQ final header length mismatch".into(),
            ));
        }
        hdr_bytes.resize(self.header_len, b' ');

        let mut prefix = [0u8; 16];
        prefix[0..4].copy_from_slice(FITQ_MAGIC);
        prefix[4..8].copy_from_slice(&FITQ_CONTAINER_VERSION.to_le_bytes());
        prefix[8..16].copy_from_slice(&(self.header_len as u64).to_le_bytes());

        let file = self
            .file
            .take()
            .ok_or_else(|| ModelError::UnsupportedFormat("FITQ stream already closed".into()))?;
        file.write_all_at(&prefix, 0)
            .and_then(|()| file.write_all_at(&hdr_bytes, 16))
            .and_then(|()| file.sync_data())
            .map_err(|source| ModelError::ConfigIo {
                path: self.tmp_path.clone(),
                source,
            })?;
        drop(file);
        fs::rename(&self.tmp_path, &self.output_path).map_err(|source| ModelError::ConfigIo {
            path: self.output_path.clone(),
            source,
        })?;
        self.committed = true;
        Ok(self.output_path.clone())
    }
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}
