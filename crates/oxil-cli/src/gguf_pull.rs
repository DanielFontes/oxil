//! Lightweight GGUF v2/v3 header probing and `repo:QUANT` pull helpers for `oxil-cli`.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Reads the first 64 KiB of a `.gguf` file and extracts `general.architecture` (`< 0.1 ms`).
#[must_use]
pub fn inspect_gguf_arch(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let mut f = File::open(path).ok()?;
    let mut buf = vec![0u8; 65_536];
    let n = f.read(&mut buf).ok()?;
    buf.truncate(n);
    if buf.len() < 24 || &buf[0..4] != b"GGUF" {
        return None;
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().ok()?);
    if version != 2 && version != 3 {
        return None;
    }
    let n_kv = u64::from_le_bytes(buf[16..24].try_into().ok()?);
    let mut pos = 24usize;
    let rd_u32 = |p: &mut usize| -> Option<u32> {
        let s = buf.get(*p..*p + 4)?;
        *p += 4;
        Some(u32::from_le_bytes(s.try_into().ok()?))
    };
    let rd_u64 = |p: &mut usize| -> Option<u64> {
        let s = buf.get(*p..*p + 8)?;
        *p += 8;
        Some(u64::from_le_bytes(s.try_into().ok()?))
    };
    let rd_str = |p: &mut usize| -> Option<String> {
        let len = usize::try_from(rd_u64(p)?).ok()?;
        let s = buf.get(*p..*p + len)?;
        *p += len;
        Some(String::from_utf8_lossy(s).into_owned())
    };
    let scalar_sz = |vt: u32| -> Option<usize> {
        match vt {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    };

    for _ in 0..n_kv.min(256) {
        let key = rd_str(&mut pos)?;
        let vt = rd_u32(&mut pos)?;
        if key == "general.architecture" && vt == 8 {
            return rd_str(&mut pos);
        }
        if let Some(sz) = scalar_sz(vt) {
            pos = pos.checked_add(sz)?;
            if pos > buf.len() {
                return None;
            }
        } else if vt == 8 {
            let _ = rd_str(&mut pos)?;
        } else if vt == 9 {
            let et = rd_u32(&mut pos)?;
            let cnt = usize::try_from(rd_u64(&mut pos)?).ok()?;
            let sz = scalar_sz(et)?;
            pos = pos.checked_add(sz.checked_mul(cnt)?)?;
            if pos > buf.len() {
                return None;
            }
        } else {
            return None;
        }
    }
    None
}

fn is_companion_gguf_name(name_lower: &str) -> bool {
    name_lower.starts_with("mmproj") || name_lower.starts_with("mtp")
}

/// Finds the primary model `.gguf` file inside `path` (either `path` itself if a file, or the
/// first non-`mmproj`/non-`mtp` `.gguf` inside `path`).
#[must_use]
pub fn find_primary_gguf(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        return is_gguf.then(|| path.to_path_buf());
    }
    let entries = fs::read_dir(path).ok()?;
    let mut cands: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !is_companion_gguf_name(&n.to_ascii_lowercase()))
        })
        .collect();
    cands.sort();
    cands.into_iter().next()
}

/// Returns `true` when `path` is a GGUF file or directory containing a `nemochonk` trunk model.
#[must_use]
pub fn is_gguf_nemochonk(path: &Path) -> bool {
    let Some(primary) = find_primary_gguf(path) else {
        return false;
    };
    let lower = primary
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if is_companion_gguf_name(&lower) {
        return false;
    }
    inspect_gguf_arch(&primary).as_deref() == Some("nemochonk")
}

/// Returns `true` when `arch` is a supported Universal Dense GGUF `general.architecture`.
#[must_use]
pub fn is_universal_gguf_arch(arch: &str) -> bool {
    matches!(
        arch.to_ascii_lowercase().as_str(),
        "muse-glimmer"
            | "muse_glimmer"
            | "muse_glimmer_text"
            | "llama"
            | "qwen2"
            | "qwen3"
            | "gemma2"
            | "gemma3"
            | "gemma3_text"
            | "mistral"
            | "mistral3"
    )
}

/// Returns `true` when `path` is a GGUF file or directory for any supported Universal dense model.
#[must_use]
pub fn is_gguf_universal(path: &Path) -> bool {
    let Some(primary) = find_primary_gguf(path) else {
        return false;
    };
    let lower = primary
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if is_companion_gguf_name(&lower) || lower.contains("dflash") {
        return false;
    }
    inspect_gguf_arch(&primary)
        .as_deref()
        .is_some_and(is_universal_gguf_arch)
}

/// Reads `{arch}.embedding_length` from the first 64 KiB of a `.gguf` file (`< 0.1 ms`).
#[must_use]
pub fn inspect_gguf_hidden_size(path: &Path) -> Option<u64> {
    let primary = find_primary_gguf(path)?;
    let arch = inspect_gguf_arch(&primary)?;
    let target_key = format!("{arch}.embedding_length");
    let mut f = File::open(&primary).ok()?;
    let mut buf = vec![0u8; 65_536];
    let n = f.read(&mut buf).ok()?;
    buf.truncate(n);
    if buf.len() < 24 || &buf[0..4] != b"GGUF" {
        return None;
    }
    let n_kv = u64::from_le_bytes(buf[16..24].try_into().ok()?);
    let mut pos = 24usize;
    let rd_u32 = |p: &mut usize| -> Option<u32> {
        let s = buf.get(*p..*p + 4)?;
        *p += 4;
        Some(u32::from_le_bytes(s.try_into().ok()?))
    };
    let rd_u64 = |p: &mut usize| -> Option<u64> {
        let s = buf.get(*p..*p + 8)?;
        *p += 8;
        Some(u64::from_le_bytes(s.try_into().ok()?))
    };
    let rd_str = |p: &mut usize| -> Option<String> {
        let len = usize::try_from(rd_u64(p)?).ok()?;
        let s = buf.get(*p..*p + len)?;
        *p += len;
        Some(String::from_utf8_lossy(s).into_owned())
    };
    let scalar_sz = |vt: u32| -> Option<usize> {
        match vt {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    };
    for _ in 0..n_kv.min(256) {
        let key = rd_str(&mut pos)?;
        let vt = rd_u32(&mut pos)?;
        if key == target_key {
            return match vt {
                4 => rd_u32(&mut pos).map(u64::from),
                10 => rd_u64(&mut pos),
                _ => None,
            };
        }
        if let Some(sz) = scalar_sz(vt) {
            pos = pos.checked_add(sz)?;
            if pos > buf.len() {
                return None;
            }
        } else if vt == 8 {
            let _ = rd_str(&mut pos)?;
        } else if vt == 9 {
            let et = rd_u32(&mut pos)?;
            let cnt = usize::try_from(rd_u64(&mut pos)?).ok()?;
            let sz = scalar_sz(et)?;
            pos = pos.checked_add(sz.checked_mul(cnt)?)?;
            if pos > buf.len() {
                return None;
            }
        } else {
            return None;
        }
    }
    None
}

/// Recursively collects Universal Dense GGUF checkpoint directories under `dir`.
pub fn collect_universal_gguf_checkpoints(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if is_gguf_universal(dir) {
        out.push(dir.to_path_buf());
        return;
    }
    if depth == 0 {
        return;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                collect_universal_gguf_checkpoints(&entry.path(), depth - 1, out);
            }
        }
    }
}

/// Returns `true` when a companion `mtp*.gguf` file sits alongside `path`.
#[must_use]
pub fn has_companion_mtp_gguf(path: &Path) -> bool {
    has_companion_prefix(path, "mtp")
}

/// Returns `true` when a companion `mmproj*.gguf` file sits alongside `path`.
#[must_use]
pub fn has_companion_mmproj_gguf(path: &Path) -> bool {
    has_companion_prefix(path, "mmproj")
}

fn has_companion_prefix(path: &Path, prefix: &str) -> bool {
    let dir = if path.is_file() {
        path.parent().unwrap_or_else(|| Path::new("."))
    } else {
        path
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        let p = e.path();
        p.is_file()
            && p.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.to_ascii_lowercase().starts_with(prefix))
    })
}

/// Normalizes a HuggingFace URL (`https://huggingface.co/...` or `https://hf.co/...`) into
/// `(org/repo, optional_subpath)` by stripping scheme, host, query/fragment, and optional
/// `/blob/<rev>/`, `/resolve/<rev>/`, `/raw/<rev>/`, or `/tree/<rev>/` segments.
#[must_use]
pub fn parse_hf_url_or_path(raw: &str) -> Option<(String, Option<String>)> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("https://huggingface.co/")
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("https://hf.co/"))
        .or_else(|| trimmed.strip_prefix("http://hf.co/"))
        .or_else(|| trimmed.strip_prefix("huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("hf.co/"));
    let is_url = rest.is_some();
    let path_str = rest.unwrap_or(trimmed);
    let path_str = path_str
        .split(['?', '#'])
        .next()
        .unwrap_or(path_str)
        .trim_matches('/');
    // Avoid misinterpreting `org/repo:QUANT` or `org/repo:sub/file.gguf` as a URL/3-part path.
    if !is_url && path_str.contains(':') {
        return None;
    }
    let parts: Vec<&str> = path_str.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    // Reject obvious local filesystem paths (`./foo`, `~/foo`, `/Users/...`).
    if !is_url
        && (trimmed.starts_with('/')
            || trimmed.starts_with('.')
            || trimmed.starts_with('~')
            || parts[0].contains(' '))
    {
        return None;
    }
    let repo = format!("{}/{}", parts[0], parts[1]);
    if parts.len() == 2 {
        return is_url.then_some((repo, None));
    }
    let sub_parts = if matches!(parts[2], "blob" | "resolve" | "raw" | "tree") && parts.len() >= 4 {
        &parts[4..]
    } else {
        &parts[2..]
    };
    if sub_parts.is_empty() {
        return is_url.then_some((repo, None));
    }
    Some((repo, Some(sub_parts.join("/"))))
}

/// Resolves `org/repo:QUANT`, `org/repo:file.gguf`, `org/repo/file.gguf`, HuggingFace file URLs,
/// or `nemochonk-iq*` GSQ-RCO presets into `(repo, folder_name, hf_include_args)`.
#[must_use]
pub fn resolve_gguf_pull_spec(raw: &str) -> Option<(String, String, Vec<String>)> {
    let q = raw.trim();
    let lower = q.to_ascii_lowercase();
    let preset: Option<(&str, &str)> = match lower.as_str() {
        "nemochonk-iq3_s" | "m5-gguf-iq3_s" => Some((
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
            "IQ3_S",
        )),
        "nemochonk-iq3_xxs" | "nemochonk-gguf" | "m5-gguf" | "m5-gguf-iq3_xxs" => Some((
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
            "IQ3_XXS",
        )),
        "nemochonk-iq2_s" | "m5-gguf-iq2_s" => Some((
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
            "IQ2_S",
        )),
        "nemochonk-iq2_xs" | "m5-gguf-iq2_xs" => Some((
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
            "IQ2_XS",
        )),
        "nemochonk-iq2_xxs" | "m5-gguf-iq2_xxs" => Some((
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
            "IQ2_XXS",
        )),
        _ => None,
    };
    let (repo, quant) = if let Some((r, qtag)) = preset {
        (r.to_owned(), qtag.to_owned())
    } else if let Some((url_repo, Some(subpath))) = parse_hf_url_or_path(q) {
        (url_repo, subpath)
    } else if let Some((repo_part, qtag)) = q.split_once(':')
        && repo_part.contains('/')
        && !qtag.trim().is_empty()
    {
        let normalized_repo =
            parse_hf_url_or_path(repo_part).map_or_else(|| repo_part.trim().to_owned(), |(r, _)| r);
        (normalized_repo, qtag.trim().to_owned())
    } else {
        return None;
    };
    let (_, repo_name) = repo.split_once('/')?;
    if repo_name.is_empty() || repo_name.contains('/') {
        return None;
    }
    let is_exact_gguf = quant.len() > 5
        && quant
            .get(quant.len() - 5..)
            .is_some_and(|ext| ext.eq_ignore_ascii_case(".gguf"));
    let (folder, args) = if is_exact_gguf {
        let base_file = quant.rsplit('/').next().unwrap_or(&quant);
        let stem = base_file[..base_file.len() - 5].trim();
        let repo_stem = repo_name
            .strip_suffix("-GGUF")
            .or_else(|| repo_name.strip_suffix("-gguf"))
            .unwrap_or(repo_name);
        let folder = if stem.is_empty() {
            repo_name.to_owned()
        } else if stem
            .to_ascii_lowercase()
            .starts_with(&repo_stem.to_ascii_lowercase())
        {
            stem.to_owned()
        } else {
            format!("{repo_name}-{}", stem.replace('/', "-"))
        };
        let mut inc = vec!["--include".to_owned(), quant.clone()];
        if !quant.contains('/') {
            inc.push("--include".to_owned());
            inc.push(format!("*/{quant}"));
        }
        inc.push("--include".to_owned());
        inc.push("mtp*.gguf".to_owned());
        (folder, inc)
    } else {
        let folder = format!("{repo_name}-{}", quant.replace('/', "-"));
        let inc = vec![
            "--include".to_owned(),
            format!("*{quant}*.gguf"),
            "--include".to_owned(),
            format!("*{quant}*/*.gguf"),
            "--include".to_owned(),
            "mtp*.gguf".to_owned(),
        ];
        (folder, inc)
    };
    Some((repo, folder, args))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_repo_quant_and_nemochonk_presets() {
        let (repo, folder, args) = resolve_gguf_pull_spec(
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS",
        )
        .unwrap_or_default();
        assert_eq!(
            repo,
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
        );
        assert_eq!(
            folder,
            "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF-IQ3_XXS"
        );
        assert!(args.iter().any(|a| a == "*IQ3_XXS*.gguf"));
        assert!(args.iter().any(|a| a == "mtp*.gguf"));

        let (p_repo, p_folder, _) = resolve_gguf_pull_spec("nemochonk-iq2_s").unwrap_or_default();
        assert_eq!(
            p_repo,
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
        );
        assert!(p_folder.ends_with("-IQ2_S"));
        assert!(resolve_gguf_pull_spec("mistral5-lite").is_none());

        // Exact `repo:filename.gguf` spec (#77): must match the filename directly, never `*...gguf*.gguf`.
        let (f_repo, f_folder, f_args) = resolve_gguf_pull_spec(
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
        )
        .unwrap_or_default();
        assert_eq!(
            f_repo,
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
        );
        assert_eq!(f_folder, "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S");
        assert!(
            f_args
                .iter()
                .any(|a| a == "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf")
        );
        assert!(
            f_args
                .iter()
                .any(|a| a == "*/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf")
        );
        assert!(f_args.iter().any(|a| a == "mtp*.gguf"));
        assert!(!f_args.iter().any(|a| a.contains(".gguf*.gguf")));

        let (_, sub_folder, sub_args) =
            resolve_gguf_pull_spec("unsloth/Model-GGUF:IQ3_S/model-IQ3_S.gguf").unwrap_or_default();
        assert_eq!(sub_folder, "model-IQ3_S");
        assert!(sub_args.iter().any(|a| a == "IQ3_S/model-IQ3_S.gguf"));
        assert!(!sub_args.iter().any(|a| a.starts_with("*/")));
    }

    #[test]
    fn resolves_hf_urls_and_slash_child_paths_issue_84() {
        for input in [
            "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf",
            "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf?download=true",
            "https://hf.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf",
            "unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf",
        ] {
            let resolved = resolve_gguf_pull_spec(input);
            assert!(resolved.is_some(), "expected GGUF pull spec for {input}");
            let (repo, folder, args) = resolved.unwrap_or_default();
            assert_eq!(repo, "unsloth/Muse-Glimmer-1.5-30B-GGUF", "input={input}");
            assert_eq!(folder, "Muse-Glimmer-1.5-30B-UD-IQ4_XS", "input={input}");
            assert!(
                args.iter()
                    .any(|a| a == "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"),
                "input={input} args={args:?}"
            );
        }

        // Repo-only HF URLs should NOT force a GGUF filter (handled by `resolve_pull_spec`).
        assert!(
            resolve_gguf_pull_spec("https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-6bit")
                .is_none()
        );
        assert_eq!(
            parse_hf_url_or_path("https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-6bit"),
            Some(("ukisai/Swift-Qwen4-35B-A3B-MLX-6bit".to_owned(), None))
        );
    }
}
