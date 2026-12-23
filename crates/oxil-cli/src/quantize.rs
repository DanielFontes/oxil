//! User-facing `oxil quantize` CLI — wraps OXIL's Metal 4 GPU FITQ+LDLQ & Q3-Mixed quantizers.
//!
//! Keeps `oxil` lean (zero `libmlx` link dependency) by delegating actual GPU tensor encoding
//! to `oxil-server --quantize ...` (same pattern as `oxil-server --check-mlx`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::discover::{expand_tilde, find_server_bin};
use crate::mlx::inject_mlx_library_path;

/// Quantization preset exposed by `oxil quantize --preset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantPreset {
    /// Mistral 5 48 GB FITQ+LDLQ trellis pack (~34.9 GiB, 2.60 bpw mixed `t2p5`/`t3`).
    Fitq48Gb,
    /// Mistral 5 Q3-Mixed affine pack (~44.2 GiB, 3-bit routed MoE + FP8/BF16 trunk).
    Q3Mixed,
    /// Explicit trellis code (`t2`, `t2p5`, `t3`, `t4`) via Metal 4 GPU FITQ encoder.
    FitqCustom,
}

/// CLI options for `oxil quantize`.
#[derive(Debug, Clone)]
pub struct QuantizeOpts {
    /// Source checkpoint directory (local path or `~/models/...`).
    pub input: PathBuf,
    /// Destination output directory.
    pub output: PathBuf,
    /// High-level preset (`48gb`, `q3`, `fitq`).
    pub preset: String,
    /// Explicit trellis code when `--preset fitq` (`t2`, `t2p5`, `t3`, `t4`).
    pub code: String,
    /// Search effort (`balanced` or `high`).
    pub effort: String,
    /// Force CPU trellis encoder instead of Metal 4 GPU.
    pub cpu: bool,
    /// Optional Hessian calibration JSON directory for LDLQ error feedback.
    pub cal_dir: Option<PathBuf>,
    /// Print resolved command and plan without quantizing.
    pub dry_run: bool,
    /// Skip generating a Hugging Face Model Card (`README.md`) in the output directory.
    pub no_model_card: bool,
}

/// Parses `--preset` into a validated [`QuantPreset`].
pub fn parse_preset(raw: &str) -> Result<QuantPreset, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "48gb" | "q2.5" | "q2.5-fitq" | "fitq-48gb" | "m5-q2.5-fitq" | "fitq-2.5" => {
            Ok(QuantPreset::Fitq48Gb)
        }
        "q3" | "q3-mixed" | "64gb" | "m5-q3-mixed" => Ok(QuantPreset::Q3Mixed),
        "fitq" | "trellis" | "custom" => Ok(QuantPreset::FitqCustom),
        other => Err(format!(
            "unknown --preset '{other}'. Use `48gb` (FITQ+LDLQ ~35 GiB), `q3` (Q3-Mixed ~44 GiB), or `fitq` (custom --code)."
        )),
    }
}

/// Validates a trellis code flag (`t2`, `t2p5`, `t3`, `t4`).
pub fn validate_code(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "t2" | "2" => Ok("t2"),
        "t2p5" | "2.5" => Ok("t2p5"),
        "t3" | "3" => Ok("t3"),
        "t4" | "4" => Ok("t4"),
        other => Err(format!(
            "unsupported trellis --code '{other}'. Expected `t2`, `t2p5`, `t3`, or `t4`."
        )),
    }
}

/// Validates a checkpoint directory and returns its detected architecture tag.
pub fn detect_quant_arch(dir: &Path) -> Result<&'static str, String> {
    if dir.join("params.json").is_file() && dir.join("tekken.json").is_file() {
        return Ok("mistral5");
    }
    if dir.join("config.json").is_file() {
        let raw = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("cannot read {}/config.json: {e}", dir.display()))?;
        let lower = raw.to_ascii_lowercase();
        if lower.contains("qwen4") {
            return Ok("qwen4");
        }
        if lower.contains("muse_glimmer") {
            return Ok("muse_glimmer");
        }
        return Ok("universal");
    }
    Err(format!(
        "{} is not a recognized checkpoint directory (missing config.json or params.json+tekken.json)",
        dir.display()
    ))
}

/// Builds the argument vector passed to `oxil-server --quantize ...`.
pub fn build_quantize_args(
    opts: &QuantizeOpts,
    preset: QuantPreset,
    arch: &str,
    code: &str,
) -> Vec<String> {
    let mut args = vec![
        "--quantize".to_owned(),
        "--input".to_owned(),
        opts.input.display().to_string(),
        "--output".to_owned(),
        opts.output.display().to_string(),
        "--arch".to_owned(),
        arch.to_owned(),
        "--preset".to_owned(),
        match preset {
            QuantPreset::Fitq48Gb => "48gb",
            QuantPreset::Q3Mixed => "q3",
            QuantPreset::FitqCustom => "fitq",
        }
        .to_owned(),
        "--code".to_owned(),
        code.to_owned(),
        "--effort".to_owned(),
        opts.effort.clone(),
    ];
    if opts.cpu {
        args.push("--cpu".to_owned());
    }
    if let Some(ref cal) = opts.cal_dir {
        args.push("--cal-dir".to_owned());
        args.push(cal.display().to_string());
    }
    args
}

/// Runs `oxil quantize`.
pub fn cmd_quantize(opts: &QuantizeOpts) -> Result<(), String> {
    let preset = parse_preset(&opts.preset)?;
    let code = validate_code(&opts.code)?;
    let input = expand_tilde(&opts.input.display().to_string());
    let output = expand_tilde(&opts.output.display().to_string());
    let arch = if opts.dry_run && !input.exists() {
        "auto"
    } else {
        detect_quant_arch(&input)?
    };
    let resolved = QuantizeOpts {
        input: input.clone(),
        output: output.clone(),
        ..opts.clone()
    };
    let args = build_quantize_args(&resolved, preset, arch, code);
    let server_bin = find_server_bin();

    if opts.dry_run {
        let bin_disp = server_bin
            .as_ref()
            .map_or_else(|_| "oxil-server".to_owned(), |p| p.display().to_string());
        println!("Arch   : {arch}");
        println!(
            "Preset : {} (code={code}, effort={})",
            opts.preset, opts.effort
        );
        println!("Input  : {}", input.display());
        println!("Output : {}", output.display());
        println!("Cmd    : {bin_disp} {}", args.join(" "));
        println!(
            "Card   : {}",
            if opts.no_model_card {
                "skipped"
            } else {
                "auto-generated README.md (oxil.dev)"
            }
        );
        return Ok(());
    }

    let Ok(bin) = server_bin else {
        return Err(
            "could not locate `oxil-server` binary (install via `brew install zach0028/oxil/oxil` or `cargo build --release`)"
                .to_owned(),
        );
    };

    println!(
        "Quantizing {} ({arch}, preset={}, backend={}) -> {}...",
        input.display(),
        opts.preset,
        if opts.cpu {
            "CPU"
        } else {
            "Direct Metal 4 GPU"
        },
        output.display()
    );
    let mut cmd = Command::new(&bin);
    inject_mlx_library_path(&mut cmd);
    let status = cmd
        .args(&args)
        .status()
        .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;
    if !status.success() {
        return Err(format!("oxil quantize failed with exit status {status}"));
    }

    if !opts.no_model_card {
        write_hf_model_card(&input, &output, arch, preset, code)?;
    }
    println!("\nQuantized pack ready at: {}", output.display());
    println!(
        "Run it locally with: `oxil models use {} && oxil start`",
        output.display()
    );
    Ok(())
}

/// Generates a Hugging Face-ready `README.md` Model Card linking `https://oxil.dev` and
/// preserving the upstream `LICENSE.md` file when present.
pub fn write_hf_model_card(
    input_dir: &Path,
    output_dir: &Path,
    arch: &str,
    preset: QuantPreset,
    code: &str,
) -> Result<(), String> {
    let license_src = input_dir.join("LICENSE.md");
    let license_dst = output_dir.join("LICENSE.md");
    if license_src.is_file() && !license_dst.exists() {
        let _ = fs::copy(&license_src, &license_dst);
    }
    let readme_dst = output_dir.join("README.md");
    if readme_dst.exists() {
        return Ok(());
    }
    let src_name = input_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let out_name = output_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("oxil-quantized");
    let format_desc = match preset {
        QuantPreset::Fitq48Gb => {
            "OXIL FITQ v1.0 (`oQh v2` QTIP Block-16 LDLQ + Trellis, ~2.60 bpw)"
        }
        QuantPreset::Q3Mixed => "OXIL Q3-Mixed (3-bit affine MoE + FP8/BF16 attention & MTP)",
        QuantPreset::FitqCustom => "OXIL FITQ v1.0 (`oQh v2` Metal 4 Trellis)",
    };
    let card = format!(
        "---\n\
         tags:\n\
         - oxil\n\
         - apple-silicon\n\
         - metal4\n\
         - fitq\n\
         - oqh-v2\n\
         ---\n\n\
         # {out_name}\n\n\
         Quantized from `{src_name}` (`{arch}`) using **OXIL** (`oxil quantize`, format: {format_desc}, code: `{code}`).\n\n\
         ## Run on Apple Silicon (Direct Metal 4, zero Python)\n\n\
         ```bash\n\
         brew install zach0028/oxil/oxil\n\
         oxil models pull <your-org>/{out_name}\n\
         oxil start\n\
         ```\n\n\
         Built with [OXIL](https://oxil.dev) — pure Rust + Direct Metal 4 inference engine for Apple Silicon.\n"
    );
    fs::write(&readme_dst, card)
        .map_err(|e| format!("failed to write {}: {e}", readme_dst.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_and_code_parsers_cover_aliases() {
        assert_eq!(parse_preset("48gb"), Ok(QuantPreset::Fitq48Gb));
        assert_eq!(parse_preset("q2.5-fitq"), Ok(QuantPreset::Fitq48Gb));
        assert_eq!(parse_preset("m5-q2.5-fitq"), Ok(QuantPreset::Fitq48Gb));
        assert_eq!(parse_preset("fitq-2.5"), Ok(QuantPreset::Fitq48Gb));
        assert_eq!(parse_preset("q3"), Ok(QuantPreset::Q3Mixed));
        assert_eq!(parse_preset("m5-q3-mixed"), Ok(QuantPreset::Q3Mixed));
        assert_eq!(parse_preset("fitq"), Ok(QuantPreset::FitqCustom));
        assert!(parse_preset("bogus").is_err());

        assert_eq!(validate_code("t2p5"), Ok("t2p5"));
        assert_eq!(validate_code("2.5"), Ok("t2p5"));
        assert!(validate_code("t9").is_err());
    }

    #[test]
    fn build_quantize_args_preserves_flags() {
        let opts = QuantizeOpts {
            input: PathBuf::from("/tmp/in"),
            output: PathBuf::from("/tmp/out"),
            preset: "48gb".to_owned(),
            code: "t2p5".to_owned(),
            effort: "high".to_owned(),
            cpu: true,
            cal_dir: Some(PathBuf::from("/tmp/cal")),
            dry_run: true,
            no_model_card: false,
        };
        let args = build_quantize_args(&opts, QuantPreset::Fitq48Gb, "mistral5", "t2p5");
        assert_eq!(args[0], "--quantize");
        assert!(args.contains(&"--cpu".to_owned()));
        assert!(args.contains(&"--cal-dir".to_owned()));
    }
}
