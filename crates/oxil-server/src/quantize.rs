//! Offline Metal 4 GPU quantization entrypoint (`oxil-server --quantize ...`).
//!
//! Invoked by `oxil quantize` so the lean `oxil` CLI stays zero-`libmlx` while reusing the
//! exact production FITQ+LDLQ and Q3-Mixed Metal 4 quantizers in `oxil_models::quantize`.

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use oxil_models::quantize::{
    FitqQuantOpts, default_m5_48gb_profile, run_fitq_quant, run_mistral5_quant_q3,
};

#[derive(Debug)]
struct QuantizeCmd {
    input: PathBuf,
    output: PathBuf,
    arch: String,
    preset: String,
    code: String,
    effort: String,
    cpu: bool,
    cal_dir: Option<PathBuf>,
    dry_run: bool,
}

fn parse_quantize_args(args: &[String]) -> Result<QuantizeCmd, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut arch = "mistral5".to_owned();
    let mut preset = "48gb".to_owned();
    let mut code = "t2p5".to_owned();
    let mut effort = "standard".to_owned();
    let mut cpu = false;
    let mut cal_dir: Option<PathBuf> = None;
    let mut dry_run = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--quantize" => {}
            "--input" => {
                i += 1;
                input = args.get(i).map(PathBuf::from);
            }
            "--output" => {
                i += 1;
                output = args.get(i).map(PathBuf::from);
            }
            "--arch" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    arch.clone_from(v);
                }
            }
            "--preset" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    preset.clone_from(v);
                }
            }
            "--code" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    code.clone_from(v);
                }
            }
            "--effort" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    effort = match v.as_str() {
                        "balanced" => "standard".to_owned(),
                        other => other.to_owned(),
                    };
                }
            }
            "--cpu" => cpu = true,
            "--dry-run" => dry_run = true,
            "--cal-dir" => {
                i += 1;
                cal_dir = args.get(i).map(PathBuf::from);
            }
            other => {
                return Err(format!("unknown --quantize flag: {other}"));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| "--quantize requires --input <DIR>".to_owned())?;
    let output = output.ok_or_else(|| "--quantize requires --output <DIR>".to_owned())?;
    Ok(QuantizeCmd {
        input,
        output,
        arch,
        preset,
        code,
        effort,
        cpu,
        cal_dir,
        dry_run,
    })
}

/// Runs `oxil-server --quantize ...` synchronously before any HTTP server initialization.
pub fn run_quantize_cli(args: &[String]) -> Result<(), Box<dyn Error>> {
    let cmd = parse_quantize_args(args)?;
    let preset_lower = cmd.preset.to_ascii_lowercase();
    if cmd.arch == "mistral5" && preset_lower == "q3" {
        if cmd.dry_run {
            println!(
                "{}",
                serde_json::json!({
                    "arch": "mistral5",
                    "preset": "q3",
                    "input": cmd.input,
                    "output": cmd.output,
                    "dry_run": true
                })
            );
            return Ok(());
        }
        return run_mistral5_quant_q3(&cmd.input, &cmd.output);
    }

    let cal_file = cmd.cal_dir.as_ref().and_then(|d| {
        if d.is_file() {
            Some(d.clone())
        } else {
            let candidate = d.join("m5_cal.bin");
            candidate.is_file().then_some(candidate)
        }
    });

    // For `--preset 48gb` on Mistral 5, automatically materialize OXIL's proven 2.60 bpw
    // sensitivity profile (with LDLQ enabled automatically when `--cal-dir` provides `m5_cal.bin`).
    let mut temp_profile: Option<PathBuf> = None;
    let profile_path = if cmd.arch == "mistral5" && preset_lower == "48gb" {
        let prof = default_m5_48gb_profile(cal_file.is_some());
        let p =
            std::env::temp_dir().join(format!("oxil_m5_48gb_profile_{}.json", std::process::id()));
        fs::write(&p, serde_json::to_vec_pretty(&prof)?)?;
        temp_profile = Some(p.clone());
        Some(p)
    } else {
        None
    };

    let res = run_fitq_quant(&FitqQuantOpts {
        arch: cmd.arch,
        input_dir: cmd.input,
        output_dir: cmd.output,
        code: cmd.code,
        effort: cmd.effort,
        use_metal: !cmd.cpu,
        dry_run: cmd.dry_run,
        max_tensors: None,
        profile_path,
        cal_file,
    });
    if let Some(p) = temp_profile {
        let _ = fs::remove_file(p);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quantize_sub_invocation_flags() {
        let args: Vec<String> = [
            "--quantize",
            "--input",
            "/tmp/src",
            "--output",
            "/tmp/dst",
            "--arch",
            "mistral5",
            "--preset",
            "48gb",
            "--code",
            "t2p5",
            "--effort",
            "balanced",
            "--cpu",
            "--dry-run",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let parsed = parse_quantize_args(&args);
        assert!(parsed.is_ok());
        if let Ok(cmd) = parsed {
            assert_eq!(cmd.arch, "mistral5");
            assert_eq!(cmd.preset, "48gb");
            assert_eq!(cmd.effort, "standard");
            assert!(cmd.cpu && cmd.dry_run);
        }
    }
}
