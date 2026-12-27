//! Checkpoint format inspection (`affine`, `oQh v2`, legacy `oQh v1`, native `FITQ v1.0`)
//! and pre-flight safety checks (ambiguous `.fitq` folders, unquantized 41 GB BF16 PLE).

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// Quantization container format detected for a local `Qwen4` checkpoint directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointFormat {
    /// Standard MLX affine or dense `.safetensors` checkpoint.
    StandardAffine,
    /// Supported `oQh v2` trellis-coded `.safetensors` checkpoint (`omlx_oqh.version == 2`).
    OqhV2,
    /// Legacy unsupported `oQh v1` rotated-affine checkpoint (`omlx_oqh.version == 1` or `.oqh_signs`).
    OqhV1Unsupported,
    /// Open native `FITQ v1.0` single-file container (`*.fitq`).
    FitqV1,
    /// Unsupported or malformed `.fitq` file (wrong magic/version).
    FitqUnsupported,
    /// Ambiguous directory containing multiple `*.fitq` files without safetensors weights.
    FitqAmbiguous(usize),
    /// Native Mistral 5 (`NemoChonk`) MXFP4 + FP8 checkpoint (`params.json` + `tekken.json`).
    Mistral5Mxfp4,
    /// OXIL Mistral 5 `Q3-Mixed` (`3-bit` affine trunk experts + native MTP/DSA/GDP) checkpoint.
    Mistral5Q3Mixed,
    /// OXIL Mistral 5 `FITQ` / `oQh v2` trellis-quantized checkpoint.
    Mistral5Fitq,
    /// Native zero-copy GGUF v3 Mistral 5 (`NemoChonk` / GSQ-RCO) checkpoint.
    Mistral5Gguf,
    /// Universal Direct Metal 4 Transformer checkpoint (`Muse Glimmer`, `Llama`, `Qwen3`, `Gemma3`).
    UniversalAffine,
    /// Native zero-copy GGUF v2/v3 Universal Dense Transformer checkpoint.
    UniversalGguf,
}

impl CheckpointFormat {
    /// Short badge printed in `oxil models list` and `oxil doctor`.
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::StandardAffine => "affine",
            Self::OqhV2 => "oQh v2",
            Self::OqhV1Unsupported => "oQh v1 (unsupported)",
            Self::FitqV1 => "FITQ v1.0",
            Self::FitqUnsupported => "FITQ (unsupported)",
            Self::FitqAmbiguous(_) => "FITQ (multi-file)",
            Self::Mistral5Mxfp4 => "M5 MXFP4+FP8",
            Self::Mistral5Q3Mixed => "M5 Q3-Mixed",
            Self::Mistral5Fitq => "M5 FITQ",
            Self::Mistral5Gguf => "M5 GGUF",
            Self::UniversalAffine => "universal",
            Self::UniversalGguf => "universal GGUF",
        }
    }

    /// Returns `true` when this checkpoint is a Mistral 5 (`NemoChonk`) family model.
    #[must_use]
    pub const fn is_mistral5(self) -> bool {
        matches!(
            self,
            Self::Mistral5Mxfp4 | Self::Mistral5Q3Mixed | Self::Mistral5Fitq | Self::Mistral5Gguf
        )
    }

    /// Returns `true` when this checkpoint format is actively rejected by `oxil-server`.
    #[must_use]
    pub const fn is_unsupported(self) -> bool {
        matches!(
            self,
            Self::OqhV1Unsupported | Self::FitqUnsupported | Self::FitqAmbiguous(_)
        )
    }
}

/// Inspected metadata and diagnostics for one local checkpoint directory.
#[derive(Debug, Clone)]
pub struct CheckpointProbe {
    /// Detected checkpoint format.
    pub format: CheckpointFormat,
    /// Human-readable bit-width or bitrate label (e.g. `"4-bit"`, `"2.5-bit"`, `"4.00bpw"`).
    pub bits_label: Option<String>,
    /// Whether vision encoder weights/config are present.
    pub has_vision: bool,
    /// Whether bundled `MTP` speculative head weights/config are present.
    pub has_mtp: bool,
    /// Whether the 20B PLE table appears unquantized (`~41 GB` BF16, e.g. `-ngram-mtp`).
    pub has_unquantized_ple: bool,
}

/// Lists direct `*.fitq` files inside `dir` in deterministic sorted order.
#[must_use]
pub fn list_fitq_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("fitq"))
        .collect();
    files.sort();
    files
}

/// Inspects `dir` to identify its quantization format, bit-width, capabilities, and safety hazards.
#[must_use]
pub fn inspect_checkpoint_dir(dir: &Path) -> CheckpointProbe {
    let resolved = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let folder_name = resolved
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let is_univ_gguf = crate::gguf_pull::is_gguf_universal(dir);
    if is_univ_gguf || crate::gguf_pull::is_gguf_nemochonk(dir) {
        let lower = folder_name.to_ascii_lowercase();
        let quant = [
            "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq4_xs", "iq4_nl", "q5_k", "q4_k",
            "q6_k", "q8_0",
        ]
        .into_iter()
        .find(|q| lower.contains(q))
        .map(str::to_ascii_uppercase);
        return CheckpointProbe {
            format: if is_univ_gguf {
                CheckpointFormat::UniversalGguf
            } else {
                CheckpointFormat::Mistral5Gguf
            },
            bits_label: quant.or_else(|| Some("GGUF".to_owned())),
            has_vision: !is_univ_gguf && crate::gguf_pull::has_companion_mmproj_gguf(dir),
            has_mtp: !is_univ_gguf && crate::gguf_pull::has_companion_mtp_gguf(dir),
            has_unquantized_ple: false,
        };
    }
    if (dir.join("params.json").is_file() && dir.join("tekken.json").is_file())
        || fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .is_some_and(|v| {
                v.get("model_type").and_then(Value::as_str) == Some("mistral_large5")
                    || v.get("text_config")
                        .and_then(|t| t.get("model_type"))
                        .and_then(Value::as_str)
                        == Some("mistral_large5")
            })
    {
        return inspect_mistral5_dir(dir, folder_name);
    }
    let config_val = fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
    let safetensors_keys = read_safetensors_key_blob(dir);
    let fitq_files = list_fitq_files(dir);
    let has_safetensors = has_safetensors_weights(dir);

    let format = detect_format(
        config_val.as_ref(),
        safetensors_keys.as_deref(),
        has_safetensors,
        &fitq_files,
    );
    let bits_label = detect_bits_label(folder_name, config_val.as_ref(), format);
    let has_vision = detect_has_vision(dir, config_val.as_ref(), safetensors_keys.as_deref());
    let has_mtp = detect_has_mtp(config_val.as_ref(), safetensors_keys.as_deref());
    let has_unquantized_ple =
        detect_unquantized_ple(folder_name, safetensors_keys.as_deref(), format);

    CheckpointProbe {
        format,
        bits_label,
        has_vision,
        has_mtp,
        has_unquantized_ple,
    }
}

fn inspect_mistral5_dir(dir: &Path, folder_name: &str) -> CheckpointProbe {
    let params = fs::read_to_string(dir.join("params.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
    let cfg = fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
    let idx = fs::read_to_string(dir.join("consolidated.safetensors.index.json"))
        .ok()
        .or_else(|| fs::read_to_string(dir.join("model.safetensors.index.json")).ok());
    let lower = folder_name.to_ascii_lowercase();
    let is_mlx_switch = idx.as_deref().is_some_and(|s| s.contains(".switch_mlp."));
    let format = if idx.as_deref().is_some_and(|s| s.contains(".tq_words\""))
        || lower.contains("fitq")
        || lower.contains("-t2")
        || lower.contains("-t3")
    {
        CheckpointFormat::Mistral5Fitq
    } else if !is_mlx_switch
        && (idx
            .as_deref()
            .is_some_and(|s| s.contains(".biases\"") || s.contains("oxil_q3"))
            || lower.contains("q3"))
    {
        CheckpointFormat::Mistral5Q3Mixed
    } else {
        CheckpointFormat::Mistral5Mxfp4
    };
    let bits_label = Some(match format {
        CheckpointFormat::Mistral5Q3Mixed => "3-bit".to_owned(),
        CheckpointFormat::Mistral5Fitq => {
            if lower.contains("q2.5") || lower.contains("2.5") {
                "2.5-bit".to_owned()
            } else {
                extract_bpw_token(&lower).unwrap_or_else(|| "FITQ".to_owned())
            }
        }
        _ => "4-bit".to_owned(),
    });
    let has_vision = idx
        .as_deref()
        .is_some_and(|s| s.contains("vision_encoder.") || s.contains("vision_tower."))
        || (idx.is_none()
            && (params
                .as_ref()
                .is_some_and(|v| v.get("vision_encoder").is_some_and(Value::is_object))
                || cfg
                    .as_ref()
                    .is_some_and(|v| v.get("vision_config").is_some_and(Value::is_object))));
    let has_mtp = params
        .as_ref()
        .is_some_and(|v| v.get("mtp").is_some_and(Value::is_object))
        || cfg.as_ref().is_some_and(|v| {
            v.get("text_config")
                .and_then(|t| t.get("mtp_config"))
                .is_some_and(Value::is_object)
        })
        || idx
            .as_deref()
            .is_some_and(|s| s.contains("\"mtp.") || s.contains(".mtp."));
    CheckpointProbe {
        format,
        bits_label,
        has_vision,
        has_mtp,
        has_unquantized_ple: false,
    }
}

/// Coarse bit-width parsed from [`CheckpointProbe::bits_label`] (e.g. `"6-bit"` -> `Some(6)`).
#[must_use]
pub fn parse_bits_label(label: &str) -> Option<u8> {
    let trimmed = label.trim().to_ascii_lowercase();
    let prefix = trimmed
        .strip_suffix("-bit")
        .or_else(|| trimmed.strip_suffix("bit"))
        .or_else(|| trimmed.strip_suffix("bpw"))?
        .trim();
    let int_part = prefix.split('.').next()?;
    int_part.parse::<u8>().ok()
}

/// Returns `true` when `dir` contains `.safetensors` weights (`index.json` or single file).
#[must_use]
pub fn has_safetensors_weights(dir: &Path) -> bool {
    dir.join("model.safetensors.index.json").is_file() || dir.join("model.safetensors").is_file()
}

fn detect_format(
    config: Option<&Value>,
    st_keys: Option<&str>,
    has_safetensors: bool,
    fitq_files: &[PathBuf],
) -> CheckpointFormat {
    // Defense-in-depth parity with `WeightStore::open`: reject `.oqh_signs` / top-level `oqh_signs`
    // unconditionally even if `omlx_oqh.version == 2` was manually edited in `config.json`.
    if let Some(keys) = st_keys
        && (keys.contains(".oqh_signs\"") || keys.contains("\"oqh_signs\""))
    {
        return CheckpointFormat::OqhV1Unsupported;
    }
    if let Some(oqh) = config.and_then(|v| v.get("omlx_oqh")) {
        return match oqh.get("version").and_then(Value::as_u64) {
            Some(2) => CheckpointFormat::OqhV2,
            _ => CheckpointFormat::OqhV1Unsupported,
        };
    }
    if let Some(keys) = st_keys
        && keys.contains(".tq_words\"")
    {
        return CheckpointFormat::OqhV2;
    }
    if !has_safetensors && !fitq_files.is_empty() {
        if fitq_files.len() > 1 {
            return CheckpointFormat::FitqAmbiguous(fitq_files.len());
        }
        return inspect_fitq_preamble(&fitq_files[0]);
    }
    if is_universal_model_config(config) {
        return CheckpointFormat::UniversalAffine;
    }
    CheckpointFormat::StandardAffine
}

fn is_universal_model_config(config: Option<&Value>) -> bool {
    let Some(v) = config else {
        return false;
    };
    let mt = v
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            v.get("text_config")
                .and_then(|t| t.get("model_type"))
                .and_then(Value::as_str)
        })
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        mt.as_str(),
        "muse_glimmer"
            | "muse_glimmer_text"
            | "llama"
            | "qwen2"
            | "qwen3"
            | "gemma2"
            | "gemma3"
            | "gemma3_text"
            | "mistral"
    )
}

/// Validates a `.fitq` file's 16-byte FITQ §3.1 preamble (`"FITQ"`, version 1, 64-byte aligned `16 + H <= len`).
#[must_use]
pub fn inspect_fitq_preamble(path: &Path) -> CheckpointFormat {
    let Ok(mut f) = File::open(path) else {
        return CheckpointFormat::FitqUnsupported;
    };
    let Ok(meta) = f.metadata() else {
        return CheckpointFormat::FitqUnsupported;
    };
    let file_len = meta.len();
    let mut head = [0u8; 16];
    if file_len < 16 || f.read_exact(&mut head).is_err() {
        return CheckpointFormat::FitqUnsupported;
    }
    if &head[0..4] != b"FITQ" || u32::from_le_bytes([head[4], head[5], head[6], head[7]]) != 1 {
        return CheckpointFormat::FitqUnsupported;
    }
    let h_len = u64::from_le_bytes([
        head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
    ]);
    match 16u64.checked_add(h_len) {
        Some(total) if total.is_multiple_of(64) && total <= file_len => CheckpointFormat::FitqV1,
        _ => CheckpointFormat::FitqUnsupported,
    }
}

fn read_safetensors_key_blob(dir: &Path) -> Option<String> {
    let index_path = dir.join("model.safetensors.index.json");
    if let Ok(raw) = fs::read_to_string(&index_path) {
        return Some(raw);
    }
    let single_path = dir.join("model.safetensors");
    let mut f = File::open(&single_path).ok()?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let hlen = usize::try_from(u64::from_le_bytes(len_buf)).ok()?;
    if hlen == 0 || hlen > 8 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; hlen];
    f.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn detect_bits_label(
    folder_name: &str,
    config: Option<&Value>,
    format: CheckpointFormat,
) -> Option<String> {
    let lower = folder_name.to_ascii_lowercase();
    for (needle, label) in [
        ("oq2.5", "2.5-bit"),
        ("oq3.5", "3.5-bit"),
        ("oq2h", "2-bit"),
        ("oq2e", "2-bit"),
        ("oq3h", "3-bit"),
        ("oq3e", "3-bit"),
        ("oq4h", "4-bit"),
        ("oq4e", "4-bit"),
        ("oq6h", "6-bit"),
        ("oq6e", "6-bit"),
        ("oq8h", "8-bit"),
        ("oq8e", "8-bit"),
    ] {
        if lower.contains(needle) {
            return Some(label.to_owned());
        }
    }
    if format == CheckpointFormat::FitqV1
        && let Some(bpw) = extract_bpw_token(&lower)
    {
        return Some(bpw);
    }
    config
        .and_then(|v| {
            v.pointer("/quantization/bits")
                .or_else(|| v.pointer("/quantization_config/bits"))
                .and_then(Value::as_u64)
        })
        .map(|b| format!("{b}-bit"))
}

fn extract_bpw_token(lower_name: &str) -> Option<String> {
    for part in lower_name.split(['-', '_']) {
        if let Some(num) = part.strip_suffix("bpw")
            && !num.is_empty()
            && !num.starts_with('.')
            && !num.ends_with('.')
            && num.bytes().all(|b| b.is_ascii_digit() || b == b'.')
            && num.parse::<f32>().is_ok()
        {
            return Some(format!("{num}bpw"));
        }
    }
    None
}

fn detect_has_vision(dir: &Path, config: Option<&Value>, st_keys: Option<&str>) -> bool {
    if let Some(raw) = st_keys {
        return raw.contains("\"visual.")
            || raw.contains(".visual.")
            || raw.contains("vision_tower");
    }
    let text_only = config
        .and_then(|v| v.get("language_model_only"))
        .and_then(Value::as_bool)
        == Some(true);
    if text_only {
        return false;
    }
    dir.join("preprocessor_config.json").is_file()
        || config.is_some_and(|v| v.get("vision_config").is_some_and(Value::is_object))
}

fn detect_has_mtp(config: Option<&Value>, st_keys: Option<&str>) -> bool {
    if let Some(raw) = st_keys {
        return raw.contains("\"mtp.") || raw.contains(".mtp.");
    }
    config.is_some_and(|v| {
        v.pointer("/text_config/mtp_num_hidden_layers")
            .or_else(|| v.pointer("/text_config/mtp/num_hidden_layers"))
            .or_else(|| v.get("num_nextn_predict_layers"))
            .and_then(Value::as_u64)
            .is_some_and(|n| n > 0)
    })
}

fn detect_unquantized_ple(
    folder_name: &str,
    st_keys: Option<&str>,
    format: CheckpointFormat,
) -> bool {
    if matches!(
        format,
        CheckpointFormat::FitqV1
            | CheckpointFormat::FitqUnsupported
            | CheckpointFormat::FitqAmbiguous(_)
    ) {
        return false;
    }
    if let Some(keys) = st_keys {
        let has_sharded = keys.contains("ngram_embedding.shards.0.weight");
        let has_per_head = keys.contains("ngram_embedding.0.weight");
        if has_sharded || has_per_head {
            let sharded_unquant = has_sharded && !keys.contains("ngram_embedding.shards.0.scales");
            let per_head_unquant = has_per_head && !keys.contains("ngram_embedding.0.scales");
            return sharded_unquant || per_head_unquant;
        }
    }
    folder_name.to_ascii_lowercase().contains("-ngram-mtp")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oxil_ckpt_info_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn detects_oqh_v2_v1_fitq_v1_ambiguous_fractional_bits_vision_and_ngram_ple() {
        // 1. oQh v2 with fractional oQ2.5h bit label and model.visual.* vision keys
        let d_v2 = temp_dir("Qwen4-35B-A3B-oQ2.5h-mtp");
        let _ = fs::write(
            d_v2.join("config.json"),
            r#"{"model_type":"qwen4_moe","quantization":{"bits":2},"omlx_oqh":{"version":2}}"#,
        );
        let _ = fs::write(
            d_v2.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.visual.patch_embed.proj.weight":"s0","language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight":"s0","language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales":"s0","mtp.fc_embedding.weight":"s0"}}"#,
        );
        let p_v2 = inspect_checkpoint_dir(&d_v2);
        assert_eq!(p_v2.format, CheckpointFormat::OqhV2);
        assert_eq!(p_v2.bits_label.as_deref(), Some("2.5-bit"));
        assert!(p_v2.has_vision);
        assert!(p_v2.has_mtp);
        assert!(!p_v2.has_unquantized_ple);

        // 2. Legacy oQh v1 flagged as unsupported
        let d_v1 = temp_dir("Qwen4-35B-A3B-oQ4h-v1");
        let _ = fs::write(
            d_v1.join("config.json"),
            r#"{"model_type":"qwen4_moe","omlx_oqh":{"version":1}}"#,
        );
        let p_v1 = inspect_checkpoint_dir(&d_v1);
        assert_eq!(p_v1.format, CheckpointFormat::OqhV1Unsupported);
        assert!(p_v1.format.is_unsupported());

        // 3. Native FITQ v1.0 single-file folder + 4.00bpw + vision_config
        let d_fitq = temp_dir("Qwen4-35B-A3B-FITQ-4.00bpw");
        let _ = fs::write(
            d_fitq.join("config.json"),
            r#"{"model_type":"qwen4_moe","language_model_only":false,"vision_config":{},"text_config":{"mtp_num_hidden_layers":1}}"#,
        );
        let mut fitq_hdr = Vec::from(&b"FITQ"[..]);
        fitq_hdr.extend_from_slice(&1u32.to_le_bytes());
        fitq_hdr.extend_from_slice(&48u64.to_le_bytes());
        fitq_hdr.extend_from_slice(&[b' '; 48]);
        let _ = fs::write(d_fitq.join("model.fitq"), &fitq_hdr);
        let p_fitq = inspect_checkpoint_dir(&d_fitq);
        assert_eq!(p_fitq.format, CheckpointFormat::FitqV1);
        assert_eq!(p_fitq.bits_label.as_deref(), Some("4.00bpw"));
        assert!(p_fitq.has_vision);
        assert!(p_fitq.has_mtp);
        assert!(!p_fitq.has_unquantized_ple);

        // 4. Ambiguous multi-.fitq folder flagged clearly
        let _ = fs::write(d_fitq.join("extra.fitq"), &fitq_hdr);
        let p_amb = inspect_checkpoint_dir(&d_fitq);
        assert_eq!(p_amb.format, CheckpointFormat::FitqAmbiguous(2));
        assert!(p_amb.format.is_unsupported());

        // 5. Unquantized 41 GB BF16 PLE detected even if folder is renamed
        let d_ng = temp_dir("renamed-qwen4-bf16-ple");
        let _ = fs::write(d_ng.join("config.json"), r#"{"model_type":"qwen4_moe"}"#);
        let _ = fs::write(
            d_ng.join("model.safetensors.index.json"),
            r#"{"weight_map":{"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight":"s0"}}"#,
        );
        let p_ng = inspect_checkpoint_dir(&d_ng);
        assert!(p_ng.has_unquantized_ple);

        // 6. Defense-in-depth: .oqh_signs overrides forged omlx_oqh.version == 2
        let d_forged = temp_dir("forged-oqh-v2-with-v1-keys");
        let _ = fs::write(
            d_forged.join("config.json"),
            r#"{"model_type":"qwen4_moe","omlx_oqh":{"version":2},"vision_config":null}"#,
        );
        let _ = fs::write(
            d_forged.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.0.mlp.oqh_signs":"s0"}}"#,
        );
        let p_forged = inspect_checkpoint_dir(&d_forged);
        assert_eq!(p_forged.format, CheckpointFormat::OqhV1Unsupported);
        assert!(!p_forged.has_vision);

        // 7. Authoritative .scales keys override misleading `-ngram-mtp` folder name
        let d_ok_ng = temp_dir("Qwen4-35B-A3B-ngram-mtp");
        let _ = fs::write(d_ok_ng.join("config.json"), r#"{"model_type":"qwen4_moe"}"#);
        let _ = fs::write(
            d_ok_ng.join("model.safetensors.index.json"),
            r#"{"weight_map":{"ngram_embedding.shards.0.weight":"s0","ngram_embedding.shards.0.scales":"s0"}}"#,
        );
        assert!(!inspect_checkpoint_dir(&d_ok_ng).has_unquantized_ple);

        // 8. Truncated .fitq preamble rejected
        let d_trunc = temp_dir("Qwen4-trunc-fitq");
        let _ = fs::write(d_trunc.join("config.json"), r#"{"model_type":"qwen4_moe"}"#);
        let _ = fs::write(
            d_trunc.join("model.fitq"),
            b"FITQ\x01\x00\x00\x00\x40\x00\x00\x00\x00\x00\x00\x00",
        );
        assert_eq!(
            inspect_checkpoint_dir(&d_trunc).format,
            CheckpointFormat::FitqUnsupported
        );

        // 9. Hybrid safetensors + .fitq rejects explicit .fitq normalization
        let d_hyb = temp_dir("Qwen4-hybrid-st-fitq");
        let _ = fs::write(d_hyb.join("config.json"), r#"{"model_type":"qwen4_moe"}"#);
        let _ = fs::write(d_hyb.join("model.safetensors"), b"dummy");
        let _ = fs::write(d_hyb.join("model.fitq"), &fitq_hdr);
        assert!(crate::discover::normalize_checkpoint_path(&d_hyb.join("model.fitq")).is_err());

        for d in [d_v2, d_v1, d_fitq, d_ng, d_forged, d_ok_ng, d_trunc, d_hyb] {
            let _ = fs::remove_dir_all(d);
        }
    }
}
