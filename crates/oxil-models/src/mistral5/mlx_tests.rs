//! End-to-end parity tests for MLX-converted Mistral 5 (`mistral_large5`, e.g. `*-mxfp4-a8-mtp`)
//! checkpoints: `config.json` parser, HF `tokenizer.json` fallback, zero-copy fused-weight &
//! stacked `U32` MXFP4 `switch_mlp` loader, Affine Q8 `gs=64` trunk + `embed_tokens` + `lm_head`,
//! and GPU logit + MTP parity against an identical native `params.json` + `tekken.json` checkpoint.

#![allow(clippy::too_many_lines, clippy::expect_used)]

use std::fs;
use std::path::Path;

use serde_json::json;

use super::mlx_test_fixtures::{
    DIM, DSA_IDX_DIM, DSA_IDX_HEADS, DSA_TOPK, EXPERT_INTER, GDP_CONV_K, GDP_HEADS, GDP_HH,
    GDP_QK_DIM, GDP_V_DIM, HEAD_DIM, HIDDEN_DIM, LATENT_DIM, N_HEADS, N_KV_HEADS, NUM_EXPERTS,
    NUM_RES, StWriter, TOP_K, VOCAB_SIZE, add_dsa_pair, add_gdp_pair, add_linear_pair,
    add_moe_pair, add_wide_logits, det_vec, write_tokenizers,
};
use super::mlx_test_quant::MlxQuant;
use super::{Mistral5Config, Mistral5KvMode, Mistral5LoadOptions, Mistral5Model, TekkenTokenizer};

fn build_paired_synthetic_checkpoints(nat_dir: &Path, mlx_dir: &Path, quant: Option<MlxQuant>) {
    fs::create_dir_all(nat_dir).expect("mkdir nat");
    fs::create_dir_all(mlx_dir).expect("mkdir mlx");
    write_tokenizers(nat_dir, mlx_dir);

    let params_json = json!({
        "dim": DIM,
        "n_layers": 6,
        "hidden_dim": HIDDEN_DIM,
        "n_heads": N_HEADS,
        "n_kv_heads": N_KV_HEADS,
        "head_dim": HEAD_DIM,
        "norm_eps": 1e-5,
        "vocab_size": VOCAB_SIZE,
        "max_position_embeddings": 4096,
        "tied_embeddings": false,
        "squared_relu_tanh_clamp_scale": 16.0,
        "hybrid_layer_pattern": "M-ME*E",
        "residual": {
            "wide_residual": {
                "num_residuals": NUM_RES,
                "retention": { "max_forget": 0.1 }
            }
        },
        "gdp": {
            "n_qk_heads": GDP_HEADS,
            "n_v_heads": GDP_HEADS,
            "qk_head_dim": GDP_QK_DIM,
            "v_head_dim": GDP_V_DIM,
            "conv_kernel_size": GDP_CONV_K,
            "num_householder": GDP_HH
        },
        "dsa": {
            "topk": DSA_TOPK,
            "n_heads": DSA_IDX_HEADS,
            "head_dim": DSA_IDX_DIM,
            "norm_eps": 1e-6,
            "fp8_kv_cache": true
        },
        "moe": {
            "num_experts": NUM_EXPERTS,
            "num_experts_per_tok": TOP_K,
            "routed_scale": 3.16,
            "expert_hidden_dim": EXPERT_INTER,
            "expert_latent_dim": LATENT_DIM,
            "num_shared_experts": 1,
            "router_bias_space": "score"
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "is_moe": true,
            "shortcut_moe": true
        }
    });
    fs::write(
        nat_dir.join("params.json"),
        serde_json::to_vec_pretty(&params_json).expect("params.json"),
    )
    .expect("write params.json");

    let mlx_config = json!({
        "model_type": "mistral_large5",
        "text_config": {
            "model_type": "mistral_large5",
            "vocab_size": VOCAB_SIZE,
            "hidden_size": DIM,
            "num_hidden_layers": 3,
            "num_attention_heads": N_HEADS,
            "num_key_value_heads": N_KV_HEADS,
            "head_dim": HEAD_DIM,
            "intermediate_size": HIDDEN_DIM,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": false,
            "layer_types": ["linear_attention", "linear_attention", "full_attention"],
            "ffn_layer_types": ["dense", "moe", "moe"],
            "index_topk_pattern": ["full"],
            "activation_tanh_clamp_scale": 16.0,
            "num_residual_streams": NUM_RES,
            "wide_residual_max_forget": 0.1,
            "linear_num_key_heads": GDP_HEADS,
            "linear_num_value_heads": GDP_HEADS,
            "linear_key_head_dim": GDP_QK_DIM,
            "linear_value_head_dim": GDP_V_DIM,
            "linear_conv_kernel_dim": GDP_CONV_K,
            "linear_num_householder": GDP_HH,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": EXPERT_INTER,
            "moe_latent_size": LATENT_DIM,
            "n_shared_experts": 1,
            "routed_scaling_factor": 3.16,
            "router_bias_space": "score",
            "index_topk": DSA_TOPK,
            "index_n_heads": DSA_IDX_HEADS,
            "index_head_dim": DSA_IDX_DIM,
            "indexer_norm_eps": 1e-6,
            "mtp_config": {
                "n_layers": 1,
                "depth": 3,
                "is_moe": true,
                "shortcut_moe": true
            }
        }
    });
    fs::write(
        mlx_dir.join("config.json"),
        serde_json::to_vec_pretty(&mlx_config).expect("config.json"),
    )
    .expect("write config.json");

    let mut nat = StWriter::new();
    let mut mlx = StWriter::with_quant(quant);
    let fnw = vec![1.0f32; DIM];

    // Embeddings (Affine Q8 on MLX, BF16 on native), readout, final norm, lm_head.
    let emb = det_vec(10, VOCAB_SIZE * DIM, 0.4);
    add_linear_pair(
        &mut nat,
        &mut mlx,
        "tok_embeddings",
        "language_model.model.embed_tokens",
        &emb,
        VOCAB_SIZE,
        DIM,
    );
    let ro = det_vec(11, NUM_RES, 0.2);
    nat.bf16("wide_residual_readout.read_logit", vec![NUM_RES], &ro);
    mlx.f32(
        "language_model.model.wide_residual_readout.read_logit",
        vec![NUM_RES],
        &ro,
    );
    nat.bf16("norm.weight", vec![DIM], &fnw);
    mlx.bf16("language_model.model.norm.weight", vec![DIM], &fnw);
    let lmh = det_vec(12, VOCAB_SIZE * DIM, 0.25);
    add_linear_pair(
        &mut nat,
        &mut mlx,
        "output",
        "language_model.lm_head",
        &lmh,
        VOCAB_SIZE,
        DIM,
    );

    // Block 0: GDP (native layers.0) + Dense FFN (native layers.1) -> MLX layers.0
    add_wide_logits(
        &mut nat,
        &mut mlx,
        "layers.0.attention_connection",
        "language_model.model.layers.0.attention_wide_residual",
        100,
    );
    nat.bf16("layers.0.attention_norm.weight", vec![DIM], &fnw);
    mlx.bf16(
        "language_model.model.layers.0.input_layernorm.weight",
        vec![DIM],
        &fnw,
    );
    add_gdp_pair(
        &mut nat,
        &mut mlx,
        "layers.0",
        "language_model.model.layers.0",
        110,
    );
    add_wide_logits(
        &mut nat,
        &mut mlx,
        "layers.1.ffn_connection",
        "language_model.model.layers.0.ffn_wide_residual",
        130,
    );
    nat.bf16("layers.1.ffn_norm.weight", vec![DIM], &fnw);
    mlx.bf16(
        "language_model.model.layers.0.post_attention_layernorm.weight",
        vec![DIM],
        &fnw,
    );
    let dw1 = det_vec(140, HIDDEN_DIM * DIM, 0.08);
    let dw2 = det_vec(141, DIM * HIDDEN_DIM, 0.08);
    add_linear_pair(
        &mut nat,
        &mut mlx,
        "layers.1.ffn.ffn.w1",
        "language_model.model.layers.0.mlp.w1",
        &dw1,
        HIDDEN_DIM,
        DIM,
    );
    add_linear_pair(
        &mut nat,
        &mut mlx,
        "layers.1.ffn.ffn.w2",
        "language_model.model.layers.0.mlp.w2",
        &dw2,
        DIM,
        HIDDEN_DIM,
    );

    // Block 1: GDP + ShortcutMoE (native layers.2 -> MLX layers.1)
    add_wide_logits(
        &mut nat,
        &mut mlx,
        "layers.2.attention_connection",
        "language_model.model.layers.1.attention_wide_residual",
        200,
    );
    nat.bf16("layers.2.attention_norm.weight", vec![DIM], &fnw);
    mlx.bf16(
        "language_model.model.layers.1.input_layernorm.weight",
        vec![DIM],
        &fnw,
    );
    add_gdp_pair(
        &mut nat,
        &mut mlx,
        "layers.2",
        "language_model.model.layers.1",
        210,
    );
    add_wide_logits(
        &mut nat,
        &mut mlx,
        "layers.2.ffn_connection",
        "language_model.model.layers.1.ffn_wide_residual",
        230,
    );
    nat.bf16("layers.2.ffn_norm.weight", vec![DIM], &fnw);
    mlx.bf16(
        "language_model.model.layers.1.post_attention_layernorm.weight",
        vec![DIM],
        &fnw,
    );
    add_moe_pair(
        &mut nat,
        &mut mlx,
        "layers.2",
        "language_model.model.layers.1",
        240,
        true,
    );

    // Block 2: DSA + ShortcutMoE (native layers.4 -> MLX layers.2)
    add_wide_logits(
        &mut nat,
        &mut mlx,
        "layers.4.attention_connection",
        "language_model.model.layers.2.attention_wide_residual",
        300,
    );
    nat.bf16("layers.4.attention_norm.weight", vec![DIM], &fnw);
    mlx.bf16(
        "language_model.model.layers.2.input_layernorm.weight",
        vec![DIM],
        &fnw,
    );
    add_dsa_pair(
        &mut nat,
        &mut mlx,
        "layers.4",
        "language_model.model.layers.2",
        310,
    );
    add_wide_logits(
        &mut nat,
        &mut mlx,
        "layers.4.ffn_connection",
        "language_model.model.layers.2.ffn_wide_residual",
        330,
    );
    nat.bf16("layers.4.ffn_norm.weight", vec![DIM], &fnw);
    mlx.bf16(
        "language_model.model.layers.2.post_attention_layernorm.weight",
        vec![DIM],
        &fnw,
    );
    add_moe_pair(
        &mut nat,
        &mut mlx,
        "layers.4",
        "language_model.model.layers.2",
        340,
        true,
    );

    // MTP head + single DSA/ShortcutMoE MTP layer.
    nat.bf16("mtp_norm_e.weight", vec![DIM], &fnw);
    nat.bf16("mtp_norm_h.weight", vec![DIM], &fnw);
    nat.bf16("mtp_norm.weight", vec![DIM], &fnw);
    mlx.bf16("language_model.mtp.norm_e.weight", vec![DIM], &fnw);
    mlx.bf16("language_model.mtp.norm_h.weight", vec![DIM], &fnw);
    mlx.bf16("language_model.mtp.norm.weight", vec![DIM], &fnw);
    let mtp_proj = det_vec(400, DIM * (DIM * 2), 0.08);
    add_linear_pair(
        &mut nat,
        &mut mlx,
        "mtp_linear",
        "language_model.mtp.eagle_linear",
        &mtp_proj,
        DIM,
        DIM * 2,
    );
    nat.bf16("mtp_layers.0.attention_norm.weight", vec![DIM], &fnw);
    nat.bf16("mtp_layers.0.ffn_norm.weight", vec![DIM], &fnw);
    mlx.bf16(
        "language_model.mtp.layers.0.input_layernorm.weight",
        vec![DIM],
        &fnw,
    );
    mlx.bf16(
        "language_model.mtp.layers.0.post_attention_layernorm.weight",
        vec![DIM],
        &fnw,
    );
    add_dsa_pair(
        &mut nat,
        &mut mlx,
        "mtp_layers.0",
        "language_model.mtp.layers.0",
        410,
    );
    add_moe_pair(
        &mut nat,
        &mut mlx,
        "mtp_layers.0",
        "language_model.mtp.layers.0",
        440,
        false,
    );

    // Intentionally use an unaligned MLX safetensors header (`(8 + header_len) % 16 == 3`) to
    // permanently regression-test real-world `mlx.core.save_safetensors` byte alignment!
    nat.write_to(&nat_dir.join("consolidated.safetensors"), 0);
    mlx.write_to(&mlx_dir.join("model.safetensors"), 3);
}

fn kl_divergence_from_logits(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let softmax = |xs: &[f32]| -> Vec<f64> {
        let mx = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = xs.iter().map(|&v| f64::from(v - mx).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    };
    let p = softmax(p_logits);
    let q = softmax(q_logits);
    p.iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| {
            if pi > 1e-12 {
                pi * (pi / qi.max(1e-12)).ln()
            } else {
                0.0
            }
        })
        .sum()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn mistral5_mlx_format_end_to_end_loader_and_logit_mtp_parity() {
    let base = std::env::temp_dir().join(format!("oxil_m5_mlx_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let nat_dir = base.join("native");
    let mlx_dir = base.join("mlx");
    build_paired_synthetic_checkpoints(&nat_dir, &mlx_dir, None);

    assert!(Mistral5Config::is_mistral5_dir(&nat_dir));
    assert!(Mistral5Config::is_mistral5_dir(&mlx_dir));
    assert!(!mlx_dir.join("params.json").exists());
    assert!(!mlx_dir.join("tekken.json").exists());

    // Verify tokenizer.json fallback produces bit-identical encodings & control token IDs.
    let tz_nat = TekkenTokenizer::load(&nat_dir).expect("load tekken.json");
    let tz_mlx = TekkenTokenizer::load(&mlx_dir).expect("load tokenizer.json fallback");
    assert_eq!(tz_nat.bos_id(), tz_mlx.bos_id());
    assert_eq!(tz_nat.eos_id(), tz_mlx.eos_id());
    assert_eq!(tz_nat.special_id("[THINK]"), tz_mlx.special_id("[THINK]"));
    let encoded_nat = tz_nat.encode_ordinary("hello world!");
    let encoded_mlx = tz_mlx.encode_ordinary("hello world!");
    assert_eq!(encoded_nat, encoded_mlx);
    assert_eq!(tz_mlx.decode(&encoded_mlx, true), "hello world!");

    let opts = Mistral5LoadOptions {
        kv_mode: Mistral5KvMode::Fp8,
        enable_mtp: true,
        quantize_trunk_fp8: false,
        vision_mode: crate::qwen4::VisionMode::Off,
    };
    let m_nat = Mistral5Model::load(&nat_dir, opts).expect("load native mistral5");
    let m_mlx = Mistral5Model::load(&mlx_dir, opts).expect("load mlx mistral5");
    assert!(m_nat.mtp_enabled());
    assert!(m_mlx.mtp_enabled());

    let prompt: Vec<u32> = vec![1, 3, 20, 45, 77, 120, 260, 275, 4, 5];
    let (tok1_nat, logits1_nat, _) = m_nat.prefill(&prompt, 8, true, true).expect("nat prefill");
    let (tok1_mlx, logits1_mlx, _) = m_mlx.prefill(&prompt, 8, true, true).expect("mlx prefill");

    let cos1 = cosine_sim(&logits1_nat, &logits1_mlx);
    let kl1 = kl_divergence_from_logits(&logits1_nat, &logits1_mlx);
    assert!(
        cos1 > 0.999 && kl1 < 3e-3,
        "prefill logit drift between native BF16 and MLX Q8+MXFP4: cos={cos1:.6}, kl={kl1:.6}"
    );
    assert_eq!(tok1_nat, tok1_mlx, "prefill argmax mismatch");

    // Verify 3-step MTP speculative draft tokens match between native and MLX checkpoints.
    let draft_nat = m_nat
        .engine()
        .mtp_draft(tok1_nat, 3)
        .expect("nat mtp_draft");
    let draft_mlx = m_mlx
        .engine()
        .mtp_draft(tok1_mlx, 3)
        .expect("mlx mtp_draft");
    assert_eq!(
        draft_nat.draft_tokens, draft_mlx.draft_tokens,
        "MTP draft tokens mismatch"
    );

    // Verify single-token decode step (M=1 GEMV path for Affine Q8).
    let mut logits2_nat = vec![0.0f32; VOCAB_SIZE];
    let mut logits2_mlx = vec![0.0f32; VOCAB_SIZE];
    let out2_nat = m_nat
        .engine()
        .forward(&[tok1_nat], true, false, false, false, &mut logits2_nat)
        .expect("nat decode");
    let out2_mlx = m_mlx
        .engine()
        .forward(&[tok1_mlx], true, false, false, false, &mut logits2_mlx)
        .expect("mlx decode");
    let cos2 = cosine_sim(&logits2_nat, &logits2_mlx);
    let kl2 = kl_divergence_from_logits(&logits2_nat, &logits2_mlx);
    assert!(
        cos2 > 0.999 && kl2 < 3e-3,
        "decode logit drift between native BF16 and MLX Q8+MXFP4: cos={cos2:.6}, kl={kl2:.6}"
    );
    assert_eq!(
        out2_nat.argmax_tokens, out2_mlx.argmax_tokens,
        "decode argmax mismatch"
    );

    let _ = fs::remove_dir_all(&base);
}

fn rel_l2(reference: &[f32], got: &[f32]) -> f64 {
    let (mut err, mut norm) = (0.0f64, 0.0f64);
    for (&r, &g) in reference.iter().zip(got) {
        err += f64::from(r - g).powi(2);
        norm += f64::from(r).powi(2);
    }
    (err / norm.max(1e-24)).sqrt()
}

/// Runs prefill (dedup and grouped `MoE`), MTP draft, `T = 1` and `T = 4` decode on a mixed-bit
/// affine checkpoint against its bit-identical native BF16 + MXFP4 twin.
fn assert_mixed_bit_parity(tag: &str, quant: MlxQuant) {
    let base = std::env::temp_dir().join(format!("oxil_m5_aff_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let nat_dir = base.join("native");
    let mlx_dir = base.join("mlx");
    build_paired_synthetic_checkpoints(&nat_dir, &mlx_dir, Some(quant));

    let opts = Mistral5LoadOptions {
        kv_mode: Mistral5KvMode::Fp8,
        enable_mtp: true,
        quantize_trunk_fp8: false,
        vision_mode: crate::qwen4::VisionMode::Off,
    };
    let m_nat = Mistral5Model::load(&nat_dir, opts).expect("load native mistral5");
    let m_mlx = Mistral5Model::load(&mlx_dir, opts).expect("load affine mlx mistral5");
    assert!(m_mlx.mtp_enabled());

    for len in [10u32, 24] {
        let prompt: Vec<u32> = (0..len).map(|i| (i * 37 + 1) % 300).collect();
        m_nat.engine().reset_cache().expect("reset nat");
        m_mlx.engine().reset_cache().expect("reset mlx");
        let (tok_nat, l_nat, _) = m_nat.prefill(&prompt, 8, true, true).expect("nat prefill");
        let (tok_mlx, l_mlx, _) = m_mlx.prefill(&prompt, 8, true, true).expect("mlx prefill");
        let err = rel_l2(&l_nat, &l_mlx);
        assert!(err < 1e-3, "{tag} prefill T={len}: rel_l2={err:e}");
        assert_eq!(tok_nat, tok_mlx, "{tag} prefill T={len} argmax");

        let draft_nat = m_nat.engine().mtp_draft(tok_nat, 3).expect("nat draft");
        let draft_mlx = m_mlx.engine().mtp_draft(tok_mlx, 3).expect("mlx draft");
        assert_eq!(
            draft_nat.draft_tokens, draft_mlx.draft_tokens,
            "{tag} MTP draft"
        );

        for tokens in [vec![tok_nat], vec![7, 19, 101, 3]] {
            let mut a = vec![0.0f32; VOCAB_SIZE];
            let mut b = vec![0.0f32; VOCAB_SIZE];
            let out_nat = m_nat
                .engine()
                .forward(&tokens, true, false, false, false, &mut a)
                .expect("nat forward");
            let out_mlx = m_mlx
                .engine()
                .forward(&tokens, true, false, false, false, &mut b)
                .expect("mlx forward");
            let err = rel_l2(&a, &b);
            let t = tokens.len();
            assert!(err < 1e-3, "{tag} forward T={t}: rel_l2={err:e}");
            assert_eq!(
                out_nat.argmax_tokens, out_mlx.argmax_tokens,
                "{tag} T={t} argmax"
            );
        }
    }
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn mistral5_mlx_oq3e_mixed_3bit_6bit_trunk_and_3bit_experts() {
    assert_mixed_bit_parity(
        "q3q6",
        MlxQuant {
            trunk: &[(3, 64), (6, 64), (3, 128), (6, 32)],
            experts: [(3, 64), (3, 64)],
            f16_scales: false,
        },
    );
}

#[test]
fn mistral5_mlx_affine_all_widths_trunk_and_mixed_experts() {
    assert_mixed_bit_parity(
        "q2458",
        MlxQuant {
            trunk: &[(2, 32), (4, 128), (5, 64), (8, 32), (4, 64), (8, 64)],
            experts: [(5, 32), (2, 128)],
            f16_scales: true,
        },
    );
}

/// Regression safety net for adaptive MTP: proves dynamic `d in {3, 0, 2, 1}` transitions keep
/// `slot_mtp_kv_pos + 1 == slot_kv_pos` invariant at every step AND match `generate_l1` bit-for-bit
/// across both standalone decode and HotSession Turn 1 -> Turn 2 prefix reuse.
#[test]
fn adaptive_mtp_dynamic_transitions_and_hot_session_match_l1_exact() {
    use std::sync::Arc;

    use crate::mistral5::{M5HotPoolConfig, Mistral5SampleParams, Mistral5SessionManager};

    let base = std::env::temp_dir().join(format!("oxil_m5_adapt_mtp_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let nat_dir = base.join("native");
    let mlx_dir = base.join("mlx");
    build_paired_synthetic_checkpoints(&nat_dir, &mlx_dir, None);

    let opts = Mistral5LoadOptions {
        kv_mode: Mistral5KvMode::Fp8,
        enable_mtp: true,
        quantize_trunk_fp8: false,
        vision_mode: crate::qwen4::VisionMode::Off,
    };
    let model = Arc::new(Mistral5Model::load(&nat_dir, opts).expect("load mistral5"));
    assert!(model.mtp_enabled());

    let prompt: Vec<u32> = vec![1, 3, 20, 45, 77, 120, 260, 275, 4, 5];
    let greedy = Mistral5SampleParams::default();
    let n_gen = 20usize;

    // 1. Ground truth L=1 vs adaptive `generate_mtp`.
    let (toks_l1, _) = model
        .generate_l1(&prompt, n_gen, greedy, 8, |_| true)
        .expect("generate_l1");
    let (toks_mtp, _) = model
        .generate_mtp(&prompt, n_gen, greedy, 8, |_| true)
        .expect("generate_mtp");
    assert_eq!(toks_mtp, toks_l1, "adaptive generate_mtp drifted from L=1");

    // 2. Explicit adversarial schedule forcing `d = 3 -> 0 -> 0 -> 2 -> 0 -> 1 -> 3 -> 0` transitions.
    let eng = model.engine();
    model.reset_cache().expect("reset");
    let (first_tok, _, _) = model.prefill(&prompt, 8, false, true).expect("prefill");
    let mut manual = vec![first_tok];
    let mut cur = first_tok;
    let schedule = [3u32, 0, 0, 2, 0, 1, 3, 0, 2, 0];
    let mut step_idx = 0usize;
    while manual.len() < n_gen {
        let kv = eng.slot_kv_pos(0).expect("kv_pos");
        let mtp = eng.slot_mtp_kv_pos(0).expect("mtp_kv_pos");
        assert_eq!(
            mtp + 1,
            kv,
            "MTP KV desync before step {step_idx}: mtp={mtp}, kv={kv}"
        );
        let rem = n_gen - manual.len();
        let d = schedule[step_idx % schedule.len()]
            .min(u32::try_from(rem.saturating_sub(1)).unwrap_or(0));
        step_idx += 1;
        if d == 0 {
            let out = eng
                .forward(&[cur], false, false, false, true, &mut [])
                .expect("L=1 sync_mtp forward");
            cur = out.argmax_tokens[0];
            manual.push(cur);
        } else {
            let dr = eng.mtp_draft(cur, d).expect("mtp_draft").draft_tokens;
            let mut vbuf = Vec::with_capacity(1 + dr.len());
            vbuf.push(cur);
            vbuf.extend_from_slice(&dr);
            let out = eng
                .forward(&vbuf, false, false, true, false, &mut [])
                .expect("spec forward");
            let mut acc = 1usize;
            let mut next = out.argmax_tokens[dr.len()];
            for (i, &cand) in dr.iter().enumerate() {
                let tgt = out.argmax_tokens[i];
                if tgt == cand {
                    acc += 1;
                    manual.push(cand);
                    if manual.len() >= n_gen {
                        break;
                    }
                } else {
                    next = tgt;
                    break;
                }
            }
            eng.commit_spec(&vbuf[..acc]).expect("commit_spec");
            if manual.len() < n_gen {
                manual.push(next);
                cur = next;
            }
        }
    }
    let kv_end = eng.slot_kv_pos(0).expect("kv_end");
    let mtp_end = eng.slot_mtp_kv_pos(0).expect("mtp_end");
    assert_eq!(mtp_end + 1, kv_end, "MTP KV desync at end of schedule");
    assert_eq!(
        manual, toks_l1,
        "dynamic d=3/0/2/1 transition schedule drifted from L=1"
    );

    // 3. HotSession Turn 1 -> Turn 2 prefix reuse under adaptive MTP matches non-MTP HotSession
    // bit-for-bit on both turns (same prefill chunking, proving zero MTP/GDP state drift).
    let cfg = M5HotPoolConfig {
        ssd_cache_dir: None,
        ..M5HotPoolConfig::default()
    };
    let sessions_mtp =
        Mistral5SessionManager::new(Arc::clone(&model), cfg.clone()).expect("session mgr mtp");
    let (t1_toks, _, _) = sessions_mtp
        .generate_session(&prompt, n_gen, greedy, |_| true, || false)
        .expect("turn 1 mtp");
    assert_eq!(t1_toks, toks_l1, "HotSession Turn 1 drifted from L=1");

    let mut prompt_t2 = prompt.clone();
    prompt_t2.extend_from_slice(&t1_toks);
    prompt_t2.extend_from_slice(&[9, 42, 88, 13]);
    let (t2_toks, _, t2_rep) = sessions_mtp
        .generate_session(&prompt_t2, 12, greedy, |_| true, || false)
        .expect("turn 2 mtp");
    assert!(
        t2_rep.prefix_reused_tokens >= prompt.len(),
        "expected HotSession Turn 2 prefix reuse, got {:?}",
        t2_rep.cache_mode
    );

    let model_nomtp = Arc::new(
        Mistral5Model::load(
            &nat_dir,
            Mistral5LoadOptions {
                enable_mtp: false,
                ..opts
            },
        )
        .expect("load nomtp"),
    );
    let sessions_nomtp = Mistral5SessionManager::new(model_nomtp, cfg).expect("session mgr nomtp");
    let (nomtp_turn1, _, _) = sessions_nomtp
        .generate_session(&prompt, n_gen, greedy, |_| true, || false)
        .expect("turn 1 nomtp");
    assert_eq!(
        t1_toks, nomtp_turn1,
        "HotSession Turn 1 drifted from no-MTP"
    );
    let (nomtp_turn2, _, _) = sessions_nomtp
        .generate_session(&prompt_t2, 12, greedy, |_| true, || false)
        .expect("turn 2 nomtp");
    assert_eq!(
        t2_toks, nomtp_turn2,
        "HotSession Turn 2 drifted from no-MTP"
    );

    let _ = fs::remove_dir_all(&base);
}
