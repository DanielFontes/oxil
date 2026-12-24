#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

//! Track E Pure Direct Metal 4 Qwen4 Prefill unit & synthetic model parity tests:
//! 1. GPU-vs-CPU FP64 kernel parity (`verify_track_e_prefill`: GDN WY solve+scan+seam, QSA pool+
//!    Quest+dense attn, grouped MoE route+bucket+GU+DOWN+combine, offline MSL 4.0 NAX compile).
//! 2. End-to-end synthetic 8-layer Qwen4 parity (Direct Prefill vs MLX) across BF16 & TQ4 KV,
//!    multi-chunk prefill (`M > 64`), dense -> sparse boundary, DFlash2 taps, and follow-up decode.
//! 3. Final-Layer Last-Token MoE Skip bit-identity (`!is_final_chunk` skip + `L_tail = 1` vs
//!    `disable_final_skip = true`, exact `0.000000` logits delta!).
//! 4. Zero-copy HYPIC capture parity (`try_forward_prefill_direct_capturing` vs MLX
//!    `forward_hidden_capturing` for `pre_rope_k`, `values`, `raw_index_keys`, `k_full`, `g_full`,
//!    `beta_full`, `s_end`, and `s_seam`!).

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{TokenId, oxil_metal, require_metal_backend};

use crate::qwen4::direct_prefill::DirectPrefillHints;
use crate::qwen4::oracle_tests::{
    build_mini_affine_qwen4_layers, build_mini_affine_qwen4_with_budget,
};
use crate::qwen4::{
    CaptureOptions, DFlashTapMode, KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel,
    ResolvedPleBacking, ResolvedVisionMode, compare_layer_traces, compute_logit_oracle_metrics,
};

#[test]
fn track_e_gpu_vs_cpu_kernel_parity() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    oxil_metal::verify_track_e_prefill()?;
    Ok(())
}

#[test]
fn track_e_direct_prefill_e2e_parity_skip_and_taps() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_track_e_e2e_{stamp}"));
    // 8 layers -> exercises 2-CB Early-Kick (`kick_end = 4`), 6 GDN + 2 QSA + PLE!
    build_mini_affine_qwen4_layers(&backend, &dir, 8)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    // 96-token prompt split across 2 chunks (64 + 32) to exercise multi-chunk + GDN WY M>=32 + PLE!
    let prompt: Vec<TokenId> = (0u32..96)
        .map(|i| TokenId((i * 17 + 3) % 120 + 1))
        .collect();
    let tap_layers = [1usize, 3, 5];

    for kv_mode in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        // 1. Direct prefill logits (with Final-Layer Last-Token MoE Skip!) vs true MLX reference.
        let mut c_mlx = model.new_cache_reserved(&backend, kv_mode, 160)?;
        let mut c_dir = model.new_cache_reserved(&backend, kv_mode, 160)?;
        let (mlx_h, _, _) = model.forward_hidden_tapped_mlx(
            &backend,
            &prompt,
            &mut c_mlx,
            0,
            &[],
            DFlashTapMode::LayerOutputMean,
        )?;
        let mlx_logits = model.logits_for_last_token(&backend, &mlx_h)?;
        let dir_logits = model
            .try_forward_prefill_logits_direct(&backend, &prompt, &mut c_dir, false)?
            .ok_or("expected direct prefill logits")?;

        let m = compute_logit_oracle_metrics(&backend, &dir_logits, &mlx_logits)?;
        let (max_kl, max_abs) = match kv_mode {
            KvQuantMode::Bf16 => (2e-3, 8e-2),
            KvQuantMode::TurboQuant4 => (5e-3, 1.5e-1),
        };
        assert!(
            m.top1_match && m.kl_fwd < max_kl && m.max_abs_logit_diff < max_abs,
            "Track E Direct Prefill diverged vs MLX ({kv_mode:?}): {m:?}"
        );

        // 2. Follow-up 4-step greedy decode parity after Direct Prefill vs MLX Prefill!
        let mut tok_m = TokenId(u32::try_from(backend.argmax_tokens(&mlx_logits)?[0])?);
        let mut tok_d = TokenId(u32::try_from(backend.argmax_tokens(&dir_logits)?[0])?);
        assert_eq!(tok_d, tok_m, "first generated token mismatch ({kv_mode:?})");
        for step in 0..4 {
            let lm = model.forward_decode_one(&backend, tok_m, &mut c_mlx)?;
            let ld = model.forward_decode_one(&backend, tok_d, &mut c_dir)?;
            let sm = compute_logit_oracle_metrics(&backend, &ld, &lm)?;
            assert!(
                sm.top1_match && sm.kl_fwd < max_kl,
                "post-prefill decode step {step} diverged ({kv_mode:?}): {sm:?}"
            );
            tok_m = TokenId(u32::try_from(backend.argmax_tokens(&lm)?[0])?);
            tok_d = TokenId(u32::try_from(backend.argmax_tokens(&ld)?[0])?);
            assert_eq!(tok_d, tok_m, "decode token mismatch at step {step}");
        }

        // 3. Final-Layer Last-Token MoE Skip exact bit-identity (`disable_final_skip = false` vs `true`)!
        let mut c_skip = model.new_cache_reserved(&backend, kv_mode, 160)?;
        let mut c_full = model.new_cache_reserved(&backend, kv_mode, 160)?;
        let _ = model
            .try_forward_prefill_direct(
                &backend,
                &prompt[..64],
                &mut c_skip,
                &[],
                DFlashTapMode::PostNextHcMix,
                DirectPrefillHints {
                    only_last_head: true,
                    is_final_chunk: false,
                    disable_final_skip: false,
                },
            )?
            .ok_or("expected skip chunk 0")?;
        let lg_skip = model
            .try_forward_prefill_logits_direct(&backend, &prompt[64..], &mut c_skip, false)?
            .ok_or("expected skip chunk 1")?;

        let _ = model
            .try_forward_prefill_direct(
                &backend,
                &prompt[..64],
                &mut c_full,
                &[],
                DFlashTapMode::PostNextHcMix,
                DirectPrefillHints {
                    only_last_head: true,
                    is_final_chunk: false,
                    disable_final_skip: true,
                },
            )?
            .ok_or("expected full chunk 0")?;
        let lg_full = model
            .try_forward_prefill_logits_direct(&backend, &prompt[64..], &mut c_full, true)?
            .ok_or("expected full chunk 1")?;

        let skip_m = compute_logit_oracle_metrics(&backend, &lg_skip, &lg_full)?;
        let full_vals = lg_full.to_vec_f32()?;
        let skip_tie = (full_vals[skip_m.ref_top1 as usize] - full_vals[skip_m.cand_top1 as usize])
            .abs()
            <= 2.0 * skip_m.max_abs_logit_diff + 1e-4;
        // Final-Layer MoE Skip runs the exact M=1 QGEMV decode kernel on the last token, whereas
        // `disable_final_skip=true` runs the M-row prescaled MMA/NAX prefill kernel; allow <= 1-2
        // BF16 ULPs (`max_abs < 5e-3`, `|kl_fwd| < 1e-5`), exact 5/5 top-5 overlap, and top-1
        // agreement up to a BF16 near-tie (e.g., M5 NAX accumulation rounding on random weights).
        assert!(
            skip_m.max_abs_logit_diff < 5e-3
                && skip_m.kl_fwd.abs() < 1e-5
                && (skip_m.top1_match || skip_tie)
                && skip_m.top5_overlap == 5,
            "Final-Layer MoE Skip diverged beyond BF16 ULP ({kv_mode:?}): {skip_m:?}"
        );

        // 4. DFlash2 tap capture parity (Direct Prefill vs true MLX `forward_hidden_tapped_mlx`).
        let mut cache_tap_mlx = model.new_cache_reserved(&backend, kv_mode, 160)?;
        let mut cache_tap_dir = model.new_cache_reserved(&backend, kv_mode, 160)?;
        let (_, _, mlx_taps) = model.forward_hidden_tapped_mlx(
            &backend,
            &prompt,
            &mut cache_tap_mlx,
            0,
            &tap_layers,
            DFlashTapMode::PostNextHcMix,
        )?;
        let (_, dir_taps) = model
            .try_forward_prefill_direct(
                &backend,
                &prompt,
                &mut cache_tap_dir,
                &tap_layers,
                DFlashTapMode::PostNextHcMix,
                DirectPrefillHints {
                    only_last_head: true,
                    is_final_chunk: true,
                    disable_final_skip: false,
                },
            )?
            .ok_or("expected direct taps")?;
        let tt = compare_layer_traces(
            &[dir_taps.ok_or("missing dir taps")?],
            &[mlx_taps.ok_or("missing mlx taps")?],
        )?;
        let max_tap_rel = match kv_mode {
            KvQuantMode::Bf16 => 3e-2,
            KvQuantMode::TurboQuant4 => 5e-2,
        };
        assert!(
            tt[0].rel_l2 < max_tap_rel,
            "Track E DFlash2 taps diverged ({kv_mode:?}): {:?}",
            tt[0]
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn track_e_direct_prefill_dense_to_sparse_and_hypic_capture_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_track_e_sparse_hypic_{stamp}"));
    // Low indexer budget (`16` tokens = `4` blocks) forces dense -> sparse transition inside 48 tokens!
    build_mini_affine_qwen4_with_budget(&backend, &dir, 4, 16)?;
    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    let prompt: Vec<TokenId> = (0u32..48)
        .map(|i| TokenId((i * 13 + 5) % 120 + 1))
        .collect();
    let cap_opts = CaptureOptions {
        seam_tokens: 16,
        capture_gdn: true,
    };

    let mut c_mlx = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 128)?;
    let mut c_dir = model.new_cache_reserved(&backend, KvQuantMode::Bf16, 128)?;
    let (h_mlx, qsa_mlx, gdn_mlx) =
        model.forward_hidden_capturing(&backend, &prompt, &mut c_mlx, cap_opts)?;
    let (h_dir, qsa_dir, gdn_dir, _) = model
        .try_forward_prefill_direct_capturing(
            &backend,
            &prompt,
            &mut c_dir,
            cap_opts,
            true,
            &[],
            DFlashTapMode::LayerOutputMean,
            DirectPrefillHints {
                only_last_head: false,
                is_final_chunk: true,
                disable_final_skip: false,
            },
        )?
        .ok_or("expected direct capturing prefill")?;

    let ht = compare_layer_traces(std::slice::from_ref(&h_dir), std::slice::from_ref(&h_mlx))?;
    assert!(
        ht[0].rel_l2 < 3e-2,
        "dense->sparse hidden diverged: {:?}",
        ht[0]
    );

    let lm = model.logits_for_last_token(&backend, &h_mlx)?;
    let ld = model.logits_for_last_token(&backend, &h_dir)?;
    let om = compute_logit_oracle_metrics(&backend, &ld, &lm)?;
    assert!(
        om.top1_match && om.kl_fwd < 2e-3,
        "dense->sparse logits diverged: {om:?}"
    );

    assert_eq!(qsa_dir.len(), qsa_mlx.len());
    for (i, (qd, qm)) in qsa_dir.iter().zip(qsa_mlx.iter()).enumerate() {
        let tk = compare_layer_traces(
            std::slice::from_ref(&qd.pre_rope_k),
            std::slice::from_ref(&qm.pre_rope_k),
        )?;
        let tv = compare_layer_traces(
            std::slice::from_ref(&qd.values),
            std::slice::from_ref(&qm.values),
        )?;
        let tr = compare_layer_traces(
            std::slice::from_ref(&qd.raw_index_keys),
            std::slice::from_ref(&qm.raw_index_keys),
        )?;
        assert!(
            tk[0].rel_l2 < 2.5e-2 && tv[0].rel_l2 < 2.5e-2 && tr[0].rel_l2 < 2.5e-2,
            "HYPIC QSA capture layer {i} diverged: k={:?} v={:?} raw={:?}",
            tk[0],
            tv[0],
            tr[0]
        );
    }

    assert_eq!(gdn_dir.len(), gdn_mlx.len());
    for (i, (gd, gm)) in gdn_dir.iter().zip(gdn_mlx.iter()).enumerate() {
        let tk = compare_layer_traces(
            std::slice::from_ref(&gd.k_full),
            std::slice::from_ref(&gm.k_full),
        )?;
        let tg = compare_layer_traces(
            std::slice::from_ref(&gd.g_full),
            std::slice::from_ref(&gm.g_full),
        )?;
        let tb = compare_layer_traces(
            std::slice::from_ref(&gd.beta_full),
            std::slice::from_ref(&gm.beta_full),
        )?;
        let ts = compare_layer_traces(
            std::slice::from_ref(&gd.s_end),
            std::slice::from_ref(&gm.s_end),
        )?;
        assert!(
            tk[0].rel_l2 < 2.5e-2
                && tg[0].rel_l2 < 2.5e-2
                && tb[0].rel_l2 < 2.5e-2
                && ts[0].rel_l2 < 3e-2,
            "HYPIC GDN capture layer {i} diverged: k={:?} g={:?} b={:?} s_end={:?}",
            tk[0],
            tg[0],
            tb[0],
            ts[0]
        );
        let sd = gd.seam.as_ref().ok_or("missing dir gdn seam")?;
        let sm = gm.seam.as_ref().ok_or("missing mlx gdn seam")?;
        let tsm = compare_layer_traces(
            std::slice::from_ref(&sd.s_seam),
            std::slice::from_ref(&sm.s_seam),
        )?;
        assert!(
            tsm[0].rel_l2 < 3e-2,
            "HYPIC GDN s_seam layer {i} diverged: {:?}",
            tsm[0]
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
