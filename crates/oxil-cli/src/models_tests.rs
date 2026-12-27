use super::*;

#[test]
fn resolves_pull_presets_and_hf_repos() {
    let q = resolve_pull_spec("qwen4").ok();
    assert_eq!(
        q.as_ref().map(|(r, _)| r.as_str()),
        Some("lmstudio-community/Qwen4-35B-A3B-MLX-4bit")
    );
    let s = resolve_pull_spec("swift-qwen4").ok();
    assert_eq!(
        s.as_ref().map(|(r, f)| (r.as_str(), f.as_str())),
        Some((
            "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
            "Swift-Qwen4-35B-A3B-MLX-4bit"
        ))
    );
    assert_eq!(resolve_pull_spec("swift").ok(), s);
    let d = resolve_pull_spec("dflash2").ok();
    assert_eq!(
        d.as_ref().map(|(_, f)| f.as_str()),
        Some("Qwen4-35B-A3B-Dflash2")
    );
    let c = resolve_pull_spec("org/Custom-Model").ok();
    assert_eq!(
        c.as_ref().map(|(r, f)| (r.as_str(), f.as_str())),
        Some(("org/Custom-Model", "Custom-Model"))
    );
    assert!(resolve_pull_spec("not-a-valid-spec").is_err());
}

#[test]
fn matches_checkpoint_queries_exact_substring_and_ambiguous() {
    let cands = vec![
        PathBuf::from("/models/Qwen4-35B-A3B-MLX-4bit"),
        PathBuf::from("/models/Qwen4-35B-A3B-oQ4e-mtp"),
        PathBuf::from("/models/Qwen4-35B-A3B-Dflash2"),
    ];
    assert_eq!(
        match_checkpoint_query(&cands, "oq4e").ok(),
        Some(cands[1].clone())
    );
    assert_eq!(
        match_checkpoint_query(&cands, "qwen4-35b-a3b-dflash2").ok(),
        Some(cands[2].clone())
    );
    assert!(match_checkpoint_query(&cands, "qwen4-35b").is_err());
    assert!(match_checkpoint_query(&cands, "llama").is_err());
}

#[test]
fn bundles_dflash_only_for_qwen4_35b_on_24gb_plus_when_missing() {
    assert!(should_bundle_dflash(
        "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
        "Swift-Qwen4-35B-A3B-MLX-4bit",
        false,
        Some(64),
        false
    ));
    assert!(should_bundle_dflash(
        "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp",
        "Qwen4-35B-A3B-oQ2.5e-mtp",
        false,
        Some(24),
        false
    ));
    // Opt-out via flag, already downloaded, <24 GB, non-35B Qwen4, or pulling dflash2 itself.
    assert!(!should_bundle_dflash(
        "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
        "Swift-Qwen4-35B-A3B-MLX-4bit",
        true,
        Some(64),
        false
    ));
    assert!(!should_bundle_dflash(
        "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
        "Swift-Qwen4-35B-A3B-MLX-4bit",
        false,
        Some(64),
        true
    ));
    assert!(!should_bundle_dflash(
        "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
        "Swift-Qwen4-35B-A3B-MLX-4bit",
        false,
        Some(16),
        false
    ));
    assert!(!should_bundle_dflash(
        "mlx-community/Qwen4-8B-MLX-4bit",
        "Qwen4-8B-MLX-4bit",
        false,
        Some(64),
        false
    ));
    assert!(!should_bundle_dflash(
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "Qwen4-35B-A3B-Dflash2",
        false,
        Some(64),
        false
    ));
}

#[test]
fn format_column_width_fits_every_checkpoint_format_badge() {
    use crate::checkpoint_info::CheckpointFormat;
    for fmt in [
        CheckpointFormat::StandardAffine,
        CheckpointFormat::OqhV2,
        CheckpointFormat::OqhV1Unsupported,
        CheckpointFormat::FitqV1,
        CheckpointFormat::FitqUnsupported,
        CheckpointFormat::FitqAmbiguous(2),
        CheckpointFormat::Mistral5Mxfp4,
        CheckpointFormat::Mistral5Q3Mixed,
        CheckpointFormat::Mistral5Fitq,
        CheckpointFormat::Mistral5Gguf,
        CheckpointFormat::UniversalAffine,
        CheckpointFormat::UniversalGguf,
    ] {
        assert!(
            fmt.badge().chars().count() <= FORMAT_COL_WIDTH,
            "badge '{}' exceeds FORMAT_COL_WIDTH={FORMAT_COL_WIDTH}",
            fmt.badge()
        );
    }
}

#[test]
fn resolves_mistral5_and_glimmer_presets_with_matching_dflash() {
    let (r_lite, f_lite) = resolve_pull_spec("mistral5-lite").unwrap_or_default();
    assert_eq!(r_lite, "oxil-engine/Mistral-5-OXIL-Lite");
    assert_eq!(f_lite, "Mistral-5-OXIL-Lite");
    assert_eq!(
        resolve_pull_spec("m5-lite").ok(),
        Some((r_lite.clone(), f_lite.clone()))
    );
    assert!(!should_bundle_dflash(
        &r_lite,
        &f_lite,
        false,
        Some(32),
        false
    ));
    assert!(should_bundle_m5_vision(&r_lite, &f_lite, false, false));
    assert!(!should_bundle_m5_vision(&r_lite, &f_lite, true, false));
    assert!(!should_bundle_m5_vision(&r_lite, &f_lite, false, true));
    assert!(should_bundle_m5_audio(&r_lite, &f_lite, false, false));
    assert!(!should_bundle_m5_audio(&r_lite, &f_lite, true, false));
    assert!(!should_bundle_m5_audio(&r_lite, &f_lite, false, true));

    let (r_q25, f_q25) = resolve_pull_spec("mistral5-q2.5").unwrap_or_default();
    assert_eq!(
        r_q25,
        "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP"
    );
    assert!(should_bundle_m5_vision(&r_q25, &f_q25, false, false));
    assert!(should_bundle_m5_audio(&r_q25, &f_q25, false, false));
    assert!(!should_bundle_dflash(
        &r_q25,
        &f_q25,
        false,
        Some(48),
        false
    ));

    let (r_q3, f_q3) = resolve_pull_spec("mistral5-q3").unwrap_or_default();
    assert_eq!(r_q3, "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
    assert_eq!(f_q3, "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
    assert!(should_bundle_m5_vision(&r_q3, &f_q3, false, false));
    assert!(should_bundle_m5_audio(&r_q3, &f_q3, false, false));
    assert!(!should_bundle_dflash(&r_q3, &f_q3, false, Some(64), false));

    let (r_nat, f_nat) = resolve_pull_spec("mistral5-native").unwrap_or_default();
    assert_eq!(r_nat, "mistralai/NemoChonk-Nano-95B-A7B-Preview");
    assert_eq!(f_nat, "NemoChonk-Nano-95B-A7B-Preview");
    // Native Preview already embeds BF16 Vision, so only Audio is auto-bundled.
    assert!(!should_bundle_m5_vision(&r_nat, &f_nat, false, false));
    assert!(should_bundle_m5_audio(&r_nat, &f_nat, false, false));
    assert!(!should_bundle_dflash(
        &r_nat,
        &f_nat,
        false,
        Some(128),
        false
    ));

    let (r_vis, f_vis) = resolve_pull_spec("mistral5-vision").unwrap_or_default();
    assert_eq!(r_vis, "oxil-engine/Mistral5-Vision-FP8");
    assert_eq!(f_vis, "Mistral5-Vision-FP8");
    assert_eq!(
        resolve_pull_spec("m5-vision").ok(),
        Some((r_vis.clone(), f_vis.clone()))
    );
    assert!(!should_bundle_m5_vision(&r_vis, &f_vis, false, false));
    assert!(!should_bundle_m5_audio(&r_vis, &f_vis, false, false));
    assert!(!should_bundle_dflash(
        &r_vis,
        &f_vis,
        false,
        Some(64),
        false
    ));

    let (r_asr, f_asr) = resolve_pull_spec("transcribe-nano").unwrap_or_default();
    assert!(!should_bundle_m5_vision(&r_asr, &f_asr, false, false));
    assert!(!should_bundle_m5_audio(&r_asr, &f_asr, false, false));

    let (r_gl, f_gl) = resolve_pull_spec("glimmer-1.5").unwrap_or_default();
    assert_eq!(r_gl, "Duckets/Muse-Glimmer-1.5-30B-MLX-4bit");
    assert!(should_bundle_dflash(&r_gl, &f_gl, false, Some(32), false));
    assert!(!should_bundle_dflash(&r_gl, &f_gl, false, Some(24), false));
    let (r_gdf, _) = resolve_pull_spec("glimmer-dflash2").unwrap_or_default();
    assert_eq!(r_gdf, "kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit");
    let (r_q3_4b, f_q3_4b) = resolve_pull_spec("qwen3-4b").unwrap_or_default();
    assert_eq!(r_q3_4b, "mlx-community/Qwen3-4B-4bit");
    assert_eq!(f_q3_4b, "Qwen3-4B-4bit");
    assert!(!should_bundle_dflash(
        &r_q3_4b,
        &f_q3_4b,
        false,
        Some(16),
        false
    ));
}
