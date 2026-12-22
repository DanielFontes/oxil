//! Unit tests for `bench_long.rs`.

use super::*;
use crate::bench_helpers::read_kv_bytes_from_telemetry;

#[test]
fn parses_context_sizes_and_rejects_out_of_bounds() {
    assert_eq!(parse_context_size("32k"), Ok(32_768));
    assert_eq!(parse_context_size("64K"), Ok(65_536));
    assert_eq!(parse_context_size("128k"), Ok(131_072));
    assert_eq!(parse_context_size("256k"), Ok(262_144));
    assert_eq!(parse_context_size("512K"), Ok(524_288));
    assert_eq!(parse_context_size("1m"), Ok(1_048_576));
    assert_eq!(parse_context_size("4096"), Ok(4_096));
    assert!(parse_context_size("2k").is_err());
    assert!(parse_context_size("2m").is_err());
    assert!(parse_context_size("abc").is_err());
    assert!(parse_context_size("").is_err());
}

#[test]
fn auto_calibrates_context_for_ram_and_model() {
    assert_eq!(
        default_long_context_tokens(0, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
        32_768
    );
    assert_eq!(
        default_long_context_tokens(24, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
        32_768
    );
    assert_eq!(
        default_long_context_tokens(24, false, "Qwen2.5-32B-Instruct-4bit").0,
        32_768
    );
    assert_eq!(
        default_long_context_tokens(24, false, "Qwen4-35B-A3B-oQ2.5e-mtp").0,
        65_536
    );
    assert_eq!(format_ctx_label(0), "0 tok");
    assert_eq!(
        default_long_context_tokens(36, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
        65_536
    );
    assert_eq!(
        default_long_context_tokens(64, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
        131_072
    );
    assert_eq!(
        default_long_context_tokens(128, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
        262_144
    );
    let (m5_64, note_64) =
        default_long_context_tokens(64, true, "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
    assert_eq!(m5_64, 65_536);
    assert!(note_64.is_some_and(|n| n.contains("--context 128k")));
    let (m5_128, note_128) =
        default_long_context_tokens(128, true, "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
    assert_eq!(m5_128, 131_072);
    assert!(note_128.is_some_and(|n| n.contains("--context 256k")));
}

#[test]
fn builds_and_evaluates_niah_prompt_needles() {
    let (prompt, a, b) = build_long_niah_prompt(32_768, false, false, 0x1234_5678_9ABC_DEF0);
    assert!(a.starts_with("OXIL-A-") && b.starts_with("OXIL-B-"));
    let idx_a = prompt.find(&a);
    let idx_b = prompt.find(&b);
    assert!(idx_a.is_some() && idx_b.is_some());
    assert!(idx_a < idx_b);
    assert_eq!(evaluate_niah(&format!("{a} {b}"), &a, &b), (true, true));
    assert_eq!(evaluate_niah(&a, &a, &b), (true, false));
    assert_eq!(evaluate_niah(&b, &a, &b), (false, true));
    assert_eq!(evaluate_niah("nothing", &a, &b), (false, false));
    assert_eq!(format_niah_result(true, true), "2/2 PASS");
    assert_eq!(format_niah_result(true, false), "1/2 FAIL (miss B)");
    assert_eq!(format_niah_result(false, false), "0/2 FAIL");
}

#[test]
fn renders_long_tui_and_markdown_cards_with_exact_width() {
    let r = LongBenchReport {
        chip: "Apple M1 Max".to_owned(),
        ram_gb: 64,
        macos: "27.0.1".to_owned(),
        loaded_model: "Swift-Qwen4-35B-A3B-MLX-4bit".to_owned(),
        decode_backend: "direct-metal4".to_owned(),
        kv_mode: "tq4".to_owned(),
        ple_offload: "ram".to_owned(),
        dflash_loaded: true,
        mtp_loaded: true,
        target_context_tokens: 131_072,
        context_auto: true,
        actual_prompt_tokens: 131_240,
        prefill_tok_s: 952.0,
        prefill_secs: 137.9,
        cold_decode_tok_s: 69.4,
        niah_found: 2,
        niah_total: 2,
        niah_needle_a_ok: true,
        niah_needle_b_ok: true,
        hot_ttft_ms: 148.2,
        hot_decode_tok_s: 72.1,
        kv_cache_mib: Some(785.4),
        swap_delta_mb: Some(0.0),
        ..LongBenchReport::default()
    };
    let card = format_long_tui_card(&r);
    let expected_w = card.lines().next().map_or(0, |l| l.chars().count());
    assert_eq!(expected_w, 68);
    for line in card.lines() {
        assert_eq!(line.chars().count(), expected_w, "misaligned row: {line}");
    }
    assert!(card.contains("2/2 PASS"));
    assert!(card.contains("785.4 MiB"));
    assert!(card.contains("+0.0 MB"));

    let wide = LongBenchReport {
        ram_gb: 1024,
        macos: "27.2.1-beta".to_owned(),
        architecture: Some("mistral5_nemochonk".to_owned()),
        decode_backend: "direct-metal4-nax (mistral5-q3)".to_owned(),
        actual_prompt_tokens: 1_048_576,
        prefill_tok_s: 12_345.0,
        prefill_secs: 1234.5,
        niah_needle_b_ok: false,
        ..r
    };
    let wide_card = format_long_tui_card(&wide);
    for line in wide_card.lines() {
        assert_eq!(
            line.chars().count(),
            expected_w,
            "misaligned wide row: {line}"
        );
    }
    let md = format_long_markdown_card(&wide);
    assert!(md.contains("`1,048,576 tok`"));
    assert!(md.contains("`1/2 FAIL (miss B)`"));
    assert!(md.contains("`785.4 MiB`"));
    assert!(md.contains("`+0.0 MB`"));
}

#[test]
fn reads_kv_bytes_from_telemetry_when_health_omits_it() {
    let dir = std::env::temp_dir().join(format!("oxil-bench-long-kv-{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let path = dir.join("telemetry.jsonl");
    let _ = fs::write(
        &path,
        "{\"ts_unix_ms\":1000,\"prompt_tokens\":32700,\"live_kv_mb\":182.5,\"live_indexer_mb\":24.5}\n",
    );
    let bytes = read_kv_bytes_from_telemetry(&path, 500, 32_710);
    assert_eq!(bytes, 207_000_000);
    let _ = fs::remove_dir_all(&dir);
}
