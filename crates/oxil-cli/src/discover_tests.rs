//! Unit tests for `discover.rs` checkpoint ranking and discovery.

use super::*;

#[test]
fn ranks_qwen4_checkpoints_by_mac_ram_tier_while_keeping_trellis_opt_in() {
    let mk = |format: CheckpointFormat, bits: Option<&str>, unq_ple: bool| CheckpointProbe {
        format,
        bits_label: bits.map(str::to_owned),
        has_vision: false,
        has_mtp: false,
        has_unquantized_ple: unq_ple,
    };
    let p4 = mk(CheckpointFormat::StandardAffine, Some("4-bit"), false);
    let p25 = mk(CheckpointFormat::StandardAffine, Some("2.5-bit"), false);
    let p8 = mk(CheckpointFormat::StandardAffine, Some("8-bit"), false);
    let p16 = mk(CheckpointFormat::StandardAffine, None, false);
    let p_unq = mk(CheckpointFormat::StandardAffine, Some("4-bit"), true);
    let p_oqh = mk(CheckpointFormat::OqhV2, Some("2.5-bit"), false);
    let p_fitq = mk(CheckpointFormat::FitqV1, Some("4.00bpw"), false);

    let q4 = "swift-qwen4-35b-a3b-mlx-4bit";
    let q25 = "qwen4-35b-a3b-oq2.5e-mtp";
    let q8 = "swift-qwen4-35b-a3b-oq8e-mtp";

    // 16 GB & 24 GB Macs prefer 2.5-bit affine over 4-bit; trellis stays opt-in.
    assert!(rank_qwen4_checkpoint(q25, &p25, Some(16)) < rank_qwen4_checkpoint(q4, &p4, Some(16)));
    assert!(rank_qwen4_checkpoint(q25, &p25, Some(24)) < rank_qwen4_checkpoint(q4, &p4, Some(24)));
    assert!(
        rank_qwen4_checkpoint(q4, &p4, Some(24))
            < rank_qwen4_checkpoint("qwen4-oq2.5h", &p_oqh, Some(24))
    );

    // 64 GB Mac prefers 4-bit Swift over 8-bit, 2.5-bit, and unquantized BF16 PLE.
    assert!(rank_qwen4_checkpoint(q4, &p4, Some(64)) < rank_qwen4_checkpoint(q8, &p8, Some(64)));
    assert!(rank_qwen4_checkpoint(q4, &p4, Some(64)) < rank_qwen4_checkpoint(q25, &p25, Some(64)));
    assert!(
        rank_qwen4_checkpoint(q4, &p4, Some(64))
            < rank_qwen4_checkpoint("qwen4-ngram-mtp", &p_unq, Some(64))
    );

    // 128 GB Studio prefers 8-bit over 4-bit, while trellis stays opt-in.
    assert!(rank_qwen4_checkpoint(q8, &p8, Some(128)) < rank_qwen4_checkpoint(q4, &p4, Some(128)));
    assert!(
        rank_qwen4_checkpoint(q4, &p4, Some(128))
            < rank_qwen4_checkpoint("qwen4-fitq", &p_fitq, Some(128))
    );

    // Numeric prefix collision checks: 16bit / 12bit / 18bit must NOT match 6bit / 2bit / 8bit.
    assert_eq!(rank_qwen4_checkpoint("qwen4-bf16bit", &p16, Some(128)), 6);
    assert_eq!(rank_qwen4_checkpoint("qwen4-12bit", &p16, Some(24)), 6);
    assert_eq!(rank_qwen4_checkpoint("qwen4-18bit", &p16, Some(128)), 6);
    // Config-derived `bits_label` works even when the folder was renamed cleanly.
    assert_eq!(rank_qwen4_checkpoint("my-custom-model", &p8, Some(128)), 0);
}

#[test]
fn recognizes_muse_glimmer_and_universal_checkpoints() {
    let glimmer = serde_json::json!({"model_type": "muse_glimmer", "text_config": {"model_type": "muse_glimmer_text"}});
    assert!(is_universal_checkpoint(
        Path::new("/tmp/Muse-Glimmer-1.5-30B-MLX-4bit"),
        &glimmer
    ));
    assert!(!is_qwen4_checkpoint(
        Path::new("/tmp/Muse-Glimmer-1.5-30B-MLX-4bit"),
        &glimmer
    ));

    let glimmer_df =
        serde_json::json!({"model_type": "dflash", "dflash_config": {"block_size": 16}});
    assert!(!is_universal_checkpoint(
        Path::new("/tmp/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"),
        &glimmer_df
    ));
    assert!(is_dflash_checkpoint(
        Path::new("/tmp/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"),
        &glimmer_df
    ));
}
