#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp, // mmap and RAM must agree exactly.
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

//! End-to-end Metal GPU integration tests for native single-file FITQ v1.0 `Qwen4MoeModel`:
//! full §11.1 verified `.fitq` container, `model.language_model.*` + `meta.names`, `int8row` &
//! `packedrow` PLE `pread` mmap (`mmap == ram` bit-exact), homogeneous + heterogeneous mixed-code
//! (`t2..t6`) MoE experts, `plain8 rot_out=1` `lm_head`, bundled `MtpDraftModel`, and `L=8 == L=1`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{TensorShape, TokenId, require_metal_backend};
use serde_json::json;

use crate::fitq::{FitqFile, TrellisCode};
use crate::qwen4::fitq_test_builder::{
    FitqBuilder, Rng, push_fitq_moe, push_full_attn, push_hc, rand_vec,
};
use crate::qwen4::{
    DFlashTapMode, KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking,
    ResolvedVisionMode,
};
use crate::{ModelError, WeightStore};

pub(super) fn build_native_fitq_qwen4(
    dir: &Path,
    ple_packedrow: bool,
    ple_exact: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng::new(0xF170_2026_0001);
    let (h, hc, lr, vocab, ne, top_k, ni, ns) = (256usize, 4, 128, 128, 8, 2, 128, 128);
    let (hk, hv, gdn_d, conv_k) = (2usize, 2, 128, 4);
    let (ple_dim, ple_shards) = (128usize, 2);

    let mut fb = FitqBuilder::new();
    let mp = "model.language_model";

    if ple_packedrow {
        fb.push_packedrow(
            &format!("{mp}.embed_tokens.weight"),
            -1,
            "embed",
            TrellisCode::T4,
            vocab,
            h,
            &mut rng,
        )?;
    } else {
        fb.push_int8row(
            &format!("{mp}.embed_tokens.weight"),
            -1,
            "embed",
            vocab,
            h,
            &mut rng,
        );
    }
    let head_sign = "HEAD.in.lm_head";
    fb.push_signs(head_sign, -1, h, h, &mut rng);
    // Exact match to aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw: plain8 lm_head with rot_out=1.
    fb.push_plain8(
        "lm_head.weight",
        -1,
        "head",
        vocab,
        h,
        h,
        1,
        Some(head_sign),
        &mut rng,
    );

    let all_seven_mix = [
        TrellisCode::T2,
        TrellisCode::T2p5,
        TrellisCode::T3,
        TrellisCode::T3p5,
        TrellisCode::T4,
        TrellisCode::T5,
        TrellisCode::T6,
        TrellisCode::T4,
    ];
    let homo_t4 = [TrellisCode::T4; 8];
    let homo_t3 = [TrellisCode::T3; 8];

    for idx in 0..4usize {
        let lp = format!("{mp}.layers.{idx}");
        let li = i64::try_from(idx)?;
        if idx == 1 {
            let pp = format!("{lp}.ple");
            let ep = format!("{pp}.ple_embedding");
            fb.push_exact_i64(
                &format!("{ep}.layer_multipliers"),
                li,
                "table_const",
                &[3],
                &[23_703_573, 20_109_073, 8_052_911],
            );
            fb.push_exact_i64(
                &format!("{ep}.ngram_heads_vocab_sizes"),
                li,
                "table_const",
                &[4],
                &[17, 19, 23, 29],
            );
            fb.push_exact_i64(
                &format!("{ep}.ngram_heads_offsets"),
                li,
                "table_const",
                &[4],
                &[0, 17, 36, 59],
            );
            for s in 0..ple_shards {
                let key = format!("{ep}.ngram_embedding.shard_{s}.weight");
                if ple_exact {
                    fb.push_exact_bf16(
                        &key,
                        li,
                        "table",
                        &[48, 32],
                        &rand_vec(&mut rng, 48 * 32, 0.05),
                    );
                } else if ple_packedrow {
                    fb.push_packedrow(&key, li, "table", TrellisCode::T3, 48, 32, &mut rng)?;
                } else {
                    fb.push_int8row(&key, li, "table", 48, 32, &mut rng);
                }
            }
            let ple_sign = "L1.in.ple.key_proj";
            fb.push_signs(ple_sign, li, ple_dim, ple_dim, &mut rng);
            fb.push_plain8(
                &format!("{pp}.key_proj.weight"),
                li,
                "ple",
                hc * h,
                ple_dim,
                ple_dim,
                128,
                Some(ple_sign),
                &mut rng,
            );
            fb.push_plain8(
                &format!("{pp}.value_proj.weight"),
                li,
                "ple",
                h,
                ple_dim,
                ple_dim,
                128,
                Some(ple_sign),
                &mut rng,
            );
            fb.push_exact_bf16(
                &format!("{pp}.conv1d.weight"),
                li,
                "conv",
                &[hc * h, 1, 2],
                &rand_vec(&mut rng, hc * h * 2, 0.05),
            );
            fb.push_exact_bf16(
                &format!("{pp}.norm_key.weight"),
                li,
                "norm",
                &[hc * h],
                &rand_vec(&mut rng, hc * h, 0.05),
            );
            fb.push_exact_bf16(
                &format!("{pp}.norm_query.weight"),
                li,
                "norm",
                &[hc * h],
                &rand_vec(&mut rng, hc * h, 0.05),
            );
            fb.push_exact_bf16(
                &format!("{pp}.norm_conv.weight"),
                li,
                "norm",
                &[hc * h],
                &rand_vec(&mut rng, hc * h, 0.05),
            );
        }

        push_hc(
            &mut fb,
            &mut rng,
            &format!("{lp}.attn_hyper_connection"),
            li,
            &format!("L{idx}A"),
            hc,
            h,
            lr,
            true,
            None,
        );
        if idx < 3 {
            let gp = format!("{lp}.linear_attn");
            let conv_dim = (2 * hk + hv) * gdn_d;
            let val_dim = hv * gdn_d;
            let qkv_sign = format!("L{idx}.in.linear_attn.qkv");
            let out_sign = format!("L{idx}.in.linear_attn.out");
            fb.push_signs(&qkv_sign, li, h, h, &mut rng);
            fb.push_signs(&out_sign, li, val_dim, val_dim, &mut rng);
            let qkv_code = if idx == 2 {
                TrellisCode::T3p5
            } else {
                TrellisCode::T6
            };
            fb.push_packed(
                &format!("{gp}.in_proj_qkv.weight"),
                li,
                "gdn",
                qkv_code,
                conv_dim,
                h,
                h,
                128,
                Some(&qkv_sign),
                &mut rng,
            );
            fb.push_packed(
                &format!("{gp}.in_proj_z.weight"),
                li,
                "gdn",
                qkv_code,
                val_dim,
                h,
                h,
                128,
                Some(&qkv_sign),
                &mut rng,
            );
            fb.push_exact_bf16(
                &format!("{gp}.in_proj_b.weight"),
                li,
                "gdn",
                &[hv, h],
                &rand_vec(&mut rng, hv * h, 0.05),
            );
            fb.push_exact_bf16(
                &format!("{gp}.in_proj_a.weight"),
                li,
                "gdn",
                &[hv, h],
                &rand_vec(&mut rng, hv * h, 0.05),
            );
            fb.push_exact_bf16(
                &format!("{gp}.conv1d.weight"),
                li,
                "conv",
                &[conv_dim, 1, conv_k],
                &rand_vec(&mut rng, conv_dim * conv_k, 0.05),
            );
            fb.push_exact_bf16(
                &format!("{gp}.A_log"),
                li,
                "gdn",
                &[hv],
                &rand_vec(&mut rng, hv, 0.1),
            );
            fb.push_exact_bf16(
                &format!("{gp}.dt_bias"),
                li,
                "gdn",
                &[hv],
                &rand_vec(&mut rng, hv, 0.1),
            );
            fb.push_exact_bf16(
                &format!("{gp}.norm.weight"),
                li,
                "norm",
                &[gdn_d],
                &rand_vec(&mut rng, gdn_d, 0.05),
            );
            fb.push_packed(
                &format!("{gp}.out_proj.weight"),
                li,
                "gdn",
                qkv_code,
                h,
                val_dim,
                val_dim,
                128,
                Some(&out_sign),
                &mut rng,
            );
        } else {
            push_full_attn(
                &mut fb,
                &mut rng,
                &format!("{lp}.self_attn"),
                li,
                "L3",
                h,
                None,
            );
        }

        push_hc(
            &mut fb,
            &mut rng,
            &format!("{lp}.mlp_hyper_connection"),
            li,
            &format!("L{idx}M"),
            hc,
            h,
            lr,
            true,
            None,
        );
        let (gu_c, dn_c, dn_ro): (&[TrellisCode], &[TrellisCode], usize) = match idx {
            0 => (&homo_t4, &homo_t4, 128),
            1 => (&all_seven_mix, &all_seven_mix, 128),
            2 => (&homo_t3, &homo_t3, 128),
            _ => (&all_seven_mix, &all_seven_mix, 1),
        };
        push_fitq_moe(
            &mut fb,
            &mut rng,
            &format!("{lp}.mlp"),
            li,
            &format!("L{idx}"),
            h,
            ne,
            ni,
            ns,
            gu_c,
            dn_c,
            dn_ro,
            None,
        );
    }

    push_hc(
        &mut fb,
        &mut rng,
        &format!("{mp}.hyper_connection_mixer"),
        -1,
        "MIX",
        hc,
        h,
        lr,
        false,
        None,
    );

    // Bundled MTP draft head (`mtp.*`) matching aktor-lab layout (packed t4).
    fb.push_exact_bf16(
        "mtp.pre_fc_norm_embedding.weight",
        -1,
        "mtp",
        &[h],
        &rand_vec(&mut rng, h, 0.05),
    );
    fb.push_exact_bf16(
        "mtp.pre_fc_norm_hidden.weight",
        -1,
        "mtp",
        &[hc * h],
        &rand_vec(&mut rng, hc * h, 0.05),
    );
    fb.push_signs("MTP.in.fc_e", -1, h, h, &mut rng);
    fb.push_signs("MTP.in.fc_h", -1, h, h, &mut rng);
    fb.push_packed(
        "mtp.fc_embedding.weight",
        -1,
        "mtp",
        TrellisCode::T4,
        h,
        h,
        h,
        128,
        Some("MTP.in.fc_e"),
        &mut rng,
    );
    fb.push_packed(
        "mtp.fc_hidden.weight",
        -1,
        "mtp",
        TrellisCode::T4,
        h,
        h,
        h,
        128,
        Some("MTP.in.fc_h"),
        &mut rng,
    );
    push_hc(
        &mut fb,
        &mut rng,
        "mtp.layers.0.attn_hyper_connection",
        -1,
        "MTPA",
        hc,
        h,
        lr,
        true,
        Some(TrellisCode::T4),
    );
    push_full_attn(
        &mut fb,
        &mut rng,
        "mtp.layers.0.self_attn",
        -1,
        "MTP",
        h,
        Some(TrellisCode::T4),
    );
    push_hc(
        &mut fb,
        &mut rng,
        "mtp.layers.0.mlp_hyper_connection",
        -1,
        "MTPM",
        hc,
        h,
        lr,
        true,
        Some(TrellisCode::T4),
    );
    push_fitq_moe(
        &mut fb,
        &mut rng,
        "mtp.layers.0.mlp",
        -1,
        "MTP",
        h,
        ne,
        ni,
        ns,
        &homo_t4,
        &homo_t4,
        128,
        Some(TrellisCode::T4),
    );
    push_hc(
        &mut fb,
        &mut rng,
        "mtp.hyper_connection_mixer",
        -1,
        "MTPX",
        hc,
        h,
        lr,
        false,
        Some(TrellisCode::T4),
    );

    let names = json!({
        "embedding": format!("{mp}.embed_tokens.weight"),
        "experts": "mlp.experts",
        "head": "lm_head.weight",
        "layers": format!("{mp}.layers."),
    });
    fb.write_to(&dir.join("model.fitq"), &names)?;

    let config = json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": h,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_parameters": { "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10] },
            "rms_norm_eps": 1e-6,
            "num_experts": ne,
            "num_experts_per_tok": top_k,
            "norm_topk_prob": true,
            "moe_intermediate_size": ni,
            "shared_expert_intermediate_size": ns,
            "hc_count": hc,
            "hc_lowrank": lr,
            "indexer_budget": 2048,
            "indexer_n_heads": 2,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "max_position_embeddings": 4096,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_dim,
            "ple_conv_kernel_size": 2,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": ple_shards,
            "linear_num_key_heads": hk,
            "linear_num_value_heads": hv,
            "linear_key_head_dim": gdn_d,
            "linear_value_head_dim": gdn_d,
            "linear_conv_kernel_dim": conv_k,
            "output_gate_type": "sigmoid",
            "vocab_size": vocab,
            "eos_token_id": 0
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;
    Ok(())
}

fn rel_l2_and_max(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    let mut max_abs = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite output: {x} vs {y}"
        );
        let d = x - y;
        max_abs = max_abs.max(d.abs());
        num += f64::from(d) * f64::from(d);
        den += f64::from(y) * f64::from(y);
    }
    ((num / den.max(1e-12)).sqrt() as f32, max_abs)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "oxil_fitq_native_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn fitq_native_qwen4_4layer_e2e_mixed_moe_mmap_ple_mtp_and_l8_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let guard = TempDirGuard::new("e2e")?;
    let dir = guard.path();
    build_native_fitq_qwen4(dir, false, false)?;
    let fitq_path = dir.join("model.fitq");

    // 1. Full FITQ §11.1 cryptographic + structural verification passes cleanly.
    let verified = FitqFile::open(&fitq_path, true)?;
    assert_eq!(verified.header().names.head, "lm_head.weight");
    assert_eq!(verified.header().names.experts, "mlp.experts");

    // 2. Load via folder (Mmap PLE) + bundled MTP in ONE WeightStore pass, AND direct `.fitq` (Ram PLE).
    let (model_mmap, mtp_opt) = Qwen4MoeModel::load_with_options_and_mtp(
        dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Mmap,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
        true,
    )?;
    assert!(model_mmap.ple_is_mmap());
    let model_ram = Qwen4MoeModel::load_with_options(
        &fitq_path,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 0,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;
    assert!(!model_ram.ple_is_mmap());

    // 3. Boot warmup covers homogeneous + mixed-code MoE + plain8 + PLE + bundled MTP.
    let reps = model_mmap.representative_layer_indices();
    assert!(
        reps.contains(&0) && reps.contains(&1) && reps.contains(&2) && reps.contains(&3),
        "expected all 4 distinct layers in warmup reps: {reps:?}"
    );
    let mtp = mtp_opt.ok_or("expected bundled FITQ MTP model")?;
    let warmup_s =
        model_mmap.warmup_serving_shaders(&backend, KvQuantMode::Bf16, Some(&mtp), None)?;
    assert!(warmup_s >= 0.0);

    // 4. Prefill (L=16) + verify (L=8): PLE mmap == PLE ram BIT-EXACT.
    let prompt: Vec<TokenId> = (1..=16).map(TokenId).collect();
    let draft: Vec<TokenId> = (17..=24).map(TokenId).collect();
    let mut c_mmap = model_mmap.new_cache_with_kv_mode(KvQuantMode::Bf16);
    let mut c_ram = model_ram.new_cache_with_kv_mode(KvQuantMode::Bf16);
    let p_mmap = model_mmap
        .forward(&backend, &prompt, &mut c_mmap)?
        .to_vec_f32()?;
    let p_ram = model_ram
        .forward(&backend, &prompt, &mut c_ram)?
        .to_vec_f32()?;
    assert_eq!(
        rel_l2_and_max(&p_mmap, &p_ram).1,
        0.0,
        "FITQ PLE prefill mmap != ram"
    );

    let (v_mmap, _, _, taps_mmap) = model_mmap.forward_verify_batch_tapped(
        &backend,
        &draft,
        &mut c_mmap,
        &[1, 3],
        DFlashTapMode::PostNextHcMix,
    )?;
    let (v_ram, _, _, taps_ram) = model_ram.forward_verify_batch_tapped(
        &backend,
        &draft,
        &mut c_ram,
        &[1, 3],
        DFlashTapMode::PostNextHcMix,
    )?;
    assert_eq!(
        model_ram.direct_metal_decline_reason(),
        None,
        "native .fitq must run Direct Metal"
    );
    let (_, v_max) = rel_l2_and_max(&v_mmap.to_vec_f32()?, &v_ram.to_vec_f32()?);
    let (_, t_max) = rel_l2_and_max(
        &taps_mmap.ok_or("missing mmap taps")?.to_vec_f32()?,
        &taps_ram.ok_or("missing ram taps")?.to_vec_f32()?,
    );
    assert_eq!(v_max, 0.0, "FITQ PLE verify logits mmap != ram");
    assert_eq!(t_max, 0.0, "FITQ PLE verify taps mmap != ram");
    assert!(model_mmap.ple_cache_stats().is_some_and(|s| s.entries > 0));

    // 5. Verify batch (L=8) vs 8x sequential decode (L=1) parity across mixed-code MoE + plain8.
    let mut c_l1 = model_ram.new_cache_with_kv_mode(KvQuantMode::Bf16);
    let _ = model_ram.forward(&backend, &prompt, &mut c_l1)?;
    let v_l8 = v_ram.to_vec_f32()?;
    let vocab = model_ram.config().vocab_size;
    let vocab_i32 = i32::try_from(vocab)?;
    let mut exact_argmax_hits = 0usize;
    for (step, &tok) in draft.iter().enumerate() {
        let l1_t = model_ram.forward(&backend, &[tok], &mut c_l1)?;
        let l1 = l1_t.to_vec_f32()?;
        let st = i32::try_from(step)?;
        let l8_t = backend.slice(&v_ram, &[0, st, 0], &[1, st + 1, vocab_i32])?;
        let kl = crate::qwen4::compute_logit_oracle_metrics(&backend, &l8_t, &l1_t)?.kl_fwd;
        let l8_slice = &v_l8[step * vocab..(step + 1) * vocab];
        let (rel, max_d) = rel_l2_and_max(l8_slice, &l1);
        // Both sides round logits to BF16 (unit roundoff 2^-8), so allow two roundoffs.
        assert!(
            rel < 7.8125e-3 && max_d <= 1.2e-2 && kl < 1e-4,
            "L=8 vs L=1 drifted at step {step}: rel={rel} max={max_d} kl={kl}"
        );
        let (a8, a1) = (argmax(l8_slice), argmax(&l1));
        if a8 == a1 {
            exact_argmax_hits += 1;
        } else {
            // Only allow an argmax swap when top-2 random BF16 logits tie within 2 * max_d.
            assert!(
                (l8_slice[a8] - l8_slice[a1]).abs() <= max_d * 2.0,
                "L=8 vs L=1 argmax diverged beyond BF16 ULP margin at step {step}: {a8} vs {a1}"
            );
        }
    }
    assert!(
        exact_argmax_hits >= 7,
        "expected >= 7/8 exact argmax matches, got {exact_argmax_hits}"
    );

    // 5b. Direct Metal FITQ L=8 vs unfused libmlx FITQ reference oracle!
    let mut c_ref = model_ram.new_cache_with_kv_mode(KvQuantMode::Bf16);
    let _ = model_ram.forward(&backend, &prompt, &mut c_ref)?;
    for (step, &tok) in draft.iter().enumerate() {
        let (ref_l, _) =
            model_ram.forward_decode_reference_one(&backend, tok, &mut c_ref, false)?;
        let st_i32 = i32::try_from(step)?;
        let dir_l = backend.slice(&v_ram, &[0, st_i32, 0], &[1, st_i32 + 1, vocab_i32])?;
        let metrics = crate::qwen4::compute_logit_oracle_metrics(&backend, &dir_l, &ref_l)?;
        assert!(
            metrics.kl_fwd < 1e-4 && metrics.top1_match,
            "native .fitq Direct Metal vs libmlx oracle diverged at step {step}: {metrics:?}"
        );
    }

    // 6. Bundled MTP draft model executes prefill + 1 draft step cleanly on native `.fitq`.
    let mut t_cache = model_mmap.new_cache_with_kv_mode(KvQuantMode::Bf16);
    let mut mtp_cache = mtp.new_cache(KvQuantMode::Bf16);
    let (tok0, last_h) = mtp.prefill_prompt(
        &model_mmap,
        &backend,
        &prompt,
        &mut t_cache,
        &mut mtp_cache,
        8,
    )?;
    assert!((tok0.0 as usize) < vocab);
    let (tok1, _) = mtp.draft_step(
        &model_mmap,
        &backend,
        &last_h,
        &[tok0],
        &mut mtp_cache,
        false,
    )?;
    assert!((tok1.0 as usize) < vocab);
    Ok(())
}

#[test]
fn fitq_packedrow_ple_mmap_and_anti_oom_and_hybrid_guards() -> Result<(), Box<dyn std::error::Error>>
{
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();

    // A. `packedrow` PLE mmap == ram bit-exact + `packedrow` embed_tokens forward_small_batch parity.
    let load_opts = |ple_backing, ple_row_cache_bytes| Qwen4LoadOptions {
        ple_backing,
        ple_row_cache_bytes,
        vision_mode: ResolvedVisionMode::Off,
    };
    let guard_pr = TempDirGuard::new("packedrow")?;
    let dir_pr = guard_pr.path();
    build_native_fitq_qwen4(dir_pr, true, false)?;
    let _ = FitqFile::open(dir_pr, true)?;
    let m_mmap =
        Qwen4MoeModel::load_with_options(dir_pr, load_opts(ResolvedPleBacking::Mmap, 512 * 1024))?;
    let m_ram = Qwen4MoeModel::load_with_options(dir_pr, load_opts(ResolvedPleBacking::Ram, 0))?;
    let ids = [TokenId(3), TokenId(7), TokenId(11), TokenId(19)];
    let mut c1 = m_mmap.new_cache_with_kv_mode(KvQuantMode::Bf16);
    let mut c2 = m_ram.new_cache_with_kv_mode(KvQuantMode::Bf16);
    let o1 = m_mmap.forward(&backend, &ids, &mut c1)?.to_vec_f32()?;
    let o2 = m_ram.forward(&backend, &ids, &mut c2)?.to_vec_f32()?;
    assert_eq!(
        rel_l2_and_max(&o1, &o2).1,
        0.0,
        "packedrow PLE mmap vs ram mismatch"
    );
    let _ = m_ram.forward(&backend, &[TokenId(19)], &mut c2)?;
    assert_eq!(
        m_ram.direct_metal_decline_reason(),
        None,
        "packedrow must run Direct Metal"
    );

    let idx_i32 = [0i32, 5, 17, 127];
    let idx_t = backend.tensor_from_i32(&idx_i32, &TensorShape::new(vec![1, 4]))?;
    let emb_full = m_ram.embed_tokens.forward(&backend, &idx_t)?.to_vec_f32()?;
    let emb_sb = m_ram
        .embed_tokens
        .forward_small_batch(&backend, &idx_i32)?
        .to_vec_f32()?;
    assert_eq!(
        rel_l2_and_max(&emb_full, &emb_sb).1,
        0.0,
        "packedrow small_batch mismatch"
    );

    // B. Hybrid directory containing both `.fitq` and `model.safetensors` is rejected cleanly.
    fs::write(dir_pr.join("model.safetensors"), b"dummy")?;
    let hybrid_err = WeightStore::open(dir_pr)
        .err()
        .ok_or("expected hybrid rejection")?;
    assert!(matches!(hybrid_err, ModelError::UnsupportedFormat(_)));

    // C. Unquantized `exact` PLE shards under `Mmap` are refused with anti-OOM guidance.
    let guard_ex = TempDirGuard::new("exact_ple")?;
    let dir_ex = guard_ex.path();
    build_native_fitq_qwen4(dir_ex, false, true)?;
    let oom_err =
        Qwen4MoeModel::load_with_options(dir_ex, load_opts(ResolvedPleBacking::Mmap, 512 * 1024))
            .err()
            .ok_or("expected anti-OOM refusal on exact PLE shards")?;
    assert!(matches!(oom_err, ModelError::UnsupportedFormat(_)));
    Ok(())
}
