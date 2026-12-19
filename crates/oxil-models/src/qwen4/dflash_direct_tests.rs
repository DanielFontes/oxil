//! Gate M2 tests for Direct 1-CB `DFlash2`: exact parity with MLX reference across
//! empty ring, context scatter, circular ring wraparound, Metal 3 & Metal 4 queues,
//! F16 target / BF16 draft mixed dtypes, and `DFlashKvSnap` CoW immutability.

use std::sync::{Mutex, OnceLock};

use oxil_backend::{ComputeBackend, MlxBackend, TensorShape, TokenId};

use super::*;
use crate::qwen4::dflash_config::{DFlashConfig, DFlashTapMode};
use crate::qwen4::dflash_conv::DFlashGroupedConv;
use crate::qwen4::dflash_layer::{DFlashDecoderLayer, maybe_quantize_linear};
use crate::qwen4::dflash_selector::CandidateSelector;
use crate::weights::{EmbeddingWeights, LinearWeights};

fn rand_like(
    backend: &MlxBackend,
    rng: &mut u64,
    shape: &[usize],
    scale: f32,
    dtype_ref: &Tensor,
) -> Result<Tensor, ModelError> {
    let n: usize = shape.iter().product();
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        *rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let f = (((*rng >> 40) & 0xFF_FFFF) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        data.push(f * scale);
    }
    let t = backend.tensor_from_f32(&data, &TensorShape::new(shape.to_vec()))?;
    let out = backend.cast_like(&t, dtype_ref)?;
    backend.eval(&out)?;
    Ok(out)
}

#[test]
fn gate_m2_direct_dflash_1cb_parity_wraparound_and_cow() -> Result<(), ModelError> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = oxil_backend::require_metal_backend!();
    let bf16_ref = backend.zeros_bf16(&[1])?;
    let f16_ref = backend.zeros_f16(&[1])?;
    let mut rng = 0xD1A5_F200_1234_5678u64;

    let n_q = 8usize;
    let n_kv = 1usize;
    let d = 128usize;
    let hidden = n_q * d; // 1024
    let inter = 256usize;
    let vocab = 128usize;
    let rank = 64usize;
    let block_size = 8usize;
    let max_ctx = 10usize; // tiny ring to force wraparound!

    let cfg = DFlashConfig {
        hidden_size: hidden,
        vocab_size: vocab,
        num_hidden_layers: 2,
        intermediate_size: inter,
        num_attention_heads: n_q,
        num_key_value_heads: n_kv,
        head_dim: d,
        sliding_window: max_ctx + block_size,
        is_causal: true,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        block_size,
        target_layer_ids: vec![0, 1],
        mask_token_id: 7,
        conv_kernel_size: 2,
        conv_group_size: 16,
        selector_rank: rank,
        selector_top_k: 16,
        output_multiplier: 1.0,
        final_logit_softcapping: None,
    };

    let fc = maybe_quantize_linear(
        &backend,
        rand_like(&backend, &mut rng, &[hidden, 2 * hidden], 0.05, &bf16_ref)?,
        true,
    )?;
    let hidden_norm = rand_like(&backend, &mut rng, &[hidden], 0.5, &bf16_ref)?;
    let norm = rand_like(&backend, &mut rng, &[hidden], 0.5, &bf16_ref)?;

    let mut layers = Vec::new();
    for _ in 0..cfg.num_hidden_layers {
        let num_groups = hidden / 16;
        let make_conv = |r: &mut u64| -> Result<DFlashGroupedConv, ModelError> {
            let s0 = backend.cast_f32(&rand_like(
                &backend,
                r,
                &[1, 2, num_groups, 16],
                0.3,
                &bf16_ref,
            )?)?;
            let s1 = backend.cast_f32(&rand_like(
                &backend,
                r,
                &[1, 2, num_groups, 16],
                0.3,
                &bf16_ref,
            )?)?;
            backend.eval(&s0)?;
            backend.eval(&s1)?;
            let kp = maybe_quantize_linear(
                &backend,
                rand_like(&backend, r, &[2 * 2 * num_groups, hidden], 0.05, &bf16_ref)?,
                true,
            )?;
            Ok(DFlashGroupedConv {
                taps: 2,
                num_groups,
                group_size: 16,
                base_side0_f32: s0,
                base_side1_f32: s1,
                kernel_projection: kp,
            })
        };
        let qkv_w = rand_like(
            &backend,
            &mut rng,
            &[(n_q + 2 * n_kv) * d, hidden],
            0.05,
            &bf16_ref,
        )?;
        let kv_w = backend.slice(
            &qkv_w,
            &[(n_q * d) as i32, 0],
            &[((n_q + 2 * n_kv) * d) as i32, hidden as i32],
        )?;
        let qkv_proj = maybe_quantize_linear(&backend, qkv_w, true)?;
        let kv_proj = maybe_quantize_linear(&backend, kv_w, true)?;
        let o_proj = maybe_quantize_linear(
            &backend,
            rand_like(&backend, &mut rng, &[hidden, hidden], 0.05, &bf16_ref)?,
            true,
        )?;
        let gate_up_proj = maybe_quantize_linear(
            &backend,
            rand_like(&backend, &mut rng, &[2 * inter, hidden], 0.05, &bf16_ref)?,
            true,
        )?;
        let down_proj = maybe_quantize_linear(
            &backend,
            rand_like(&backend, &mut rng, &[hidden, inter], 0.05, &bf16_ref)?,
            true,
        )?;
        layers.push(DFlashDecoderLayer {
            input_layernorm: rand_like(&backend, &mut rng, &[hidden], 0.5, &bf16_ref)?,
            post_attention_layernorm: rand_like(&backend, &mut rng, &[hidden], 0.5, &bf16_ref)?,
            attention_conv: Some(make_conv(&mut rng)?),
            mlp_conv: Some(make_conv(&mut rng)?),
            qkv_proj,
            kv_proj,
            o_proj,
            q_norm: rand_like(&backend, &mut rng, &[d], 0.5, &bf16_ref)?,
            k_norm: rand_like(&backend, &mut rng, &[d], 0.5, &bf16_ref)?,
            gate_up_proj,
            down_proj,
        });
    }

    let selector = CandidateSelector {
        rank,
        top_k: 16,
        output_multiplier: 1.0,
        softcap: None,
        hidden_projection: LinearWeights::Dense(rand_like(
            &backend,
            &mut rng,
            &[rank, hidden],
            0.05,
            &bf16_ref,
        )?),
        predecessor_codebook: rand_like(&backend, &mut rng, &[vocab, rank], 0.1, &bf16_ref)?,
        successor_codebook: rand_like(&backend, &mut rng, &[vocab, rank], 0.1, &bf16_ref)?,
    };

    let draft = DFlash2DraftModel {
        attn_scale: (d as f32).powf(-0.5),
        config: cfg.clone(),
        tap_mode: DFlashTapMode::PostNextHcMix,
        quantized_q8: true,
        fc,
        hidden_norm,
        layers,
        norm,
        selector,
        mask_tiled_cache: OnceLock::new(),
        direct_plan: Mutex::new(None),
    };

    // F16 quantized target `embed_tokens` + `lm_head` (matching Swift-Qwen4-MLX-4bit!).
    let emb_f16 = rand_like(&backend, &mut rng, &[vocab, hidden], 0.2, &f16_ref)?;
    let emb_q = backend.quantize_affine(&emb_f16, 64, 4)?;
    let lm_f16 = rand_like(&backend, &mut rng, &[vocab, hidden], 0.2, &f16_ref)?;
    let lm_q = backend.quantize_affine(&lm_f16, 64, 8)?;
    backend.eval(&emb_q.weight)?;
    backend.eval(&emb_q.scales)?;
    backend.eval(&emb_q.biases)?;
    backend.eval(&lm_q.weight)?;
    backend.eval(&lm_q.scales)?;
    backend.eval(&lm_q.biases)?;

    let emb_w = EmbeddingWeights::Quantized {
        weight: emb_q.weight,
        scales: emb_q.scales,
        biases: Some(emb_q.biases),
        bits: 4,
        group_size: 64,
        mode: "affine".to_owned(),
    };
    let lm_w = LinearWeights::Quantized {
        weight: lm_q.weight,
        scales: lm_q.scales,
        biases: Some(lm_q.biases),
        bits: 8,
        group_size: 64,
        mode: "affine".to_owned(),
    };

    let embed_desc = inspect_embedding(&backend, &emb_w, hidden)?.unwrap();
    let lm_desc = inspect_linear(&backend, &lm_w)?.unwrap();

    let mut plan_layers = Vec::new();
    for layer in &draft.layers {
        let iln = inspect_tensor_aligned(&backend, &layer.input_layernorm)?
            .unwrap()
            .0;
        let pln = inspect_tensor_aligned(&backend, &layer.post_attention_layernorm)?
            .unwrap()
            .0;
        let qn = inspect_tensor_aligned(&backend, &layer.q_norm)?.unwrap().0;
        let kn = inspect_tensor_aligned(&backend, &layer.k_norm)?.unwrap().0;
        plan_layers.push(DFlashLayerDesc {
            input_ln_buf: iln.mtl_buf,
            input_ln_off: iln.offset,
            post_attn_ln_buf: pln.mtl_buf,
            post_attn_ln_off: pln.offset,
            q_norm_buf: qn.mtl_buf,
            q_norm_off: qn.offset,
            k_norm_buf: kn.mtl_buf,
            k_norm_off: kn.offset,
            attn_conv: inspect_conv(&backend, layer.attention_conv.as_ref(), hidden)?.unwrap(),
            mlp_conv: inspect_conv(&backend, layer.mlp_conv.as_ref(), hidden)?.unwrap(),
            qkv_proj: inspect_linear(&backend, &layer.qkv_proj)?.unwrap(),
            kv_proj: inspect_linear(&backend, &layer.kv_proj)?.unwrap(),
            o_proj: inspect_linear(&backend, &layer.o_proj)?.unwrap(),
            gate_up_proj: inspect_linear(&backend, &layer.gate_up_proj)?.unwrap(),
            down_proj: inspect_linear(&backend, &layer.down_proj)?.unwrap(),
        });
    }
    let hn = inspect_tensor_aligned(&backend, &draft.hidden_norm)?
        .unwrap()
        .0;
    let nm = inspect_tensor_aligned(&backend, &draft.norm)?.unwrap().0;
    let pcb = inspect_tensor_aligned(&backend, &draft.selector.predecessor_codebook)?
        .unwrap()
        .0;
    let scb = inspect_tensor_aligned(&backend, &draft.selector.successor_codebook)?
        .unwrap()
        .0;
    let plan = DFlashPlanDesc {
        hidden_size: hidden as u32,
        vocab_size: vocab as u32,
        intermediate_size: inter as u32,
        num_heads: n_q as u32,
        num_kv_heads: n_kv as u32,
        head_dim: d as u32,
        block_size: block_size as u32,
        mask_token_id: cfg.mask_token_id,
        selector_rank: rank as u32,
        selector_top_k: 16,
        rope_theta: cfg.rope_theta,
        rms_norm_eps: cfg.rms_norm_eps,
        output_multiplier: 1.0,
        softcap: 0.0,
        is_causal: true,
        norms_is_f16: false,
        embed_tokens: embed_desc,
        lm_head: lm_desc,
        fc: inspect_linear(&backend, &draft.fc)?.unwrap(),
        hidden_norm_buf: hn.mtl_buf,
        hidden_norm_off: hn.offset,
        norm_buf: nm.mtl_buf,
        norm_off: nm.offset,
        sel_hidden_proj: inspect_linear(&backend, &draft.selector.hidden_projection)?.unwrap(),
        sel_pred_cb_buf: pcb.mtl_buf,
        sel_pred_cb_off: pcb.offset,
        sel_succ_cb_buf: scb.mtl_buf,
        sel_succ_cb_off: scb.offset,
        layers: plan_layers,
    };

    let taps1 = rand_like(&backend, &mut rng, &[1, 6, 2 * hidden], 0.2, &f16_ref)?;
    let taps2 = rand_like(&backend, &mut rng, &[1, 6, 2 * hidden], 0.2, &f16_ref)?;

    let run_mlx = |ring: &DFlashKvRing, anchor: TokenId| -> Result<SelectedDraftPath, ModelError> {
        let bi = to_i32(block_size)?;
        let hi = to_i32(hidden)?;
        let pos_offset = to_i32(ring.seq_pos)?;
        let a_row = backend.reshape(
            &emb_w.forward_single(&backend, anchor.0 as i32)?,
            &[1, 1, hi],
        )?;
        let m_row = backend.reshape(
            &emb_w.forward_single(&backend, cfg.mask_token_id as i32)?,
            &[1, 1, hi],
        )?;
        let mut hidden_t = backend.concat2(&a_row, &backend.tile(&m_row, &[1, bi - 1, 1])?, 1)?;
        hidden_t = backend.cast_like(&hidden_t, &bf16_ref)?;
        let attn_scale = (d as f32).powf(-0.5);
        for (layer, slot) in draft.layers.iter().zip(ring.layers.iter()) {
            hidden_t = layer.forward_block(
                &backend,
                &hidden_t,
                slot,
                ring.ctx_len,
                &cfg,
                attn_scale,
                pos_offset,
            )?;
        }
        let normed = backend.rms_norm(&hidden_t, &draft.norm, cfg.rms_norm_eps)?;
        let prop = backend.slice(&normed, &[0, 1, 0], &[1, bi, hi])?;
        let logits = lm_w.forward_qmm(&backend, &prop)?;
        draft
            .selector
            .select_path(&backend, &logits, &prop, anchor, 0.0, &[], 0, 0)
    };

    // Test BOTH Metal 3 (prefer_metal4=false) AND Metal 4 (prefer_metal4=true)!
    for use_m4 in [false, true] {
        let mut ring_mlx = draft.new_ring();
        let mut ring_dir = draft.new_ring();

        for (step_idx, maybe_taps) in [None, Some(&taps1), Some(&taps2)].into_iter().enumerate() {
            let anchor = TokenId((step_idx as u32) * 3 + 5);
            let snap_before = (step_idx == 2).then(|| ring_dir.snapshot());
            let snap_k0_before = snap_before
                .as_ref()
                .and_then(|_| ring_dir.layers[0].keys.as_ref())
                .map(Tensor::to_vec_f32)
                .transpose()?;

            if let Some(taps) = maybe_taps {
                let taps_bf16 = backend.cast_like(taps, &bf16_ref)?;
                draft.append_context_hidden(&backend, &taps_bf16, &mut ring_mlx)?;
            }
            let p_mlx = run_mlx(&ring_mlx, anchor)?;

            let (ctx_raw, ctx_f16, n_ctx) = if let Some(taps) = maybe_taps {
                let info = backend.inspect_metal_buf(taps)?;
                (Some(info.raw), info.dtype == 1, 6u32)
            } else {
                (None, false, 0u32)
            };
            let mut rk_b = Vec::new();
            let mut rk_o = Vec::new();
            let mut rv_b = Vec::new();
            let mut rv_o = Vec::new();
            for slot in &mut ring_dir.layers {
                if n_ctx > 0 {
                    if slot.keys.is_none() {
                        let z = backend.zeros_bf16(&[1, n_kv as i32, max_ctx as i32, 128])?;
                        backend.eval(&z)?;
                        slot.keys = Some(z);
                    }
                    if slot.values.is_none() {
                        let z = backend.zeros_bf16(&[1, n_kv as i32, max_ctx as i32, 128])?;
                        backend.eval(&z)?;
                        slot.values = Some(z);
                    }
                    let ki = backend.ensure_mutable_metal_buf(slot.keys.as_mut().unwrap())?;
                    let vi = backend.ensure_mutable_metal_buf(slot.values.as_mut().unwrap())?;
                    rk_b.push(ki.raw.mtl_buf);
                    rk_o.push(ki.raw.offset);
                    rv_b.push(vi.raw.mtl_buf);
                    rv_o.push(vi.raw.offset);
                } else {
                    rk_b.push(0);
                    rk_o.push(0);
                    rv_b.push(0);
                    rv_o.push(0);
                }
            }
            let start_pos = ring_dir.seq_pos as i32;
            let write_head = ring_dir.write_head as u32;
            let new_ctx = (ring_dir.ctx_len + n_ctx as usize).min(max_ctx);
            backend.sync_for_metal();
            let out = oxil_metal::dflash_step(
                &plan,
                ctx_raw,
                ctx_f16,
                n_ctx,
                write_head,
                start_pos,
                &rk_b,
                &rk_o,
                &rv_b,
                &rv_o,
                false,
                max_ctx as u32,
                new_ctx as u32,
                anchor.0,
                start_pos + n_ctx as i32,
                0,
                0,
                vocab as u32,
                false,
                use_m4,
            )
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
            if n_ctx > 0 {
                ring_dir.seq_pos += n_ctx as usize;
                ring_dir.ctx_len = new_ctx;
                ring_dir.write_head = (ring_dir.write_head + n_ctx as usize) % max_ctx;
            }
            let slots = cfg.num_proposals();
            let cand_ids: Vec<Vec<u32>> = (0..slots)
                .map(|s| out.cand_ids[s * 16..(s + 1) * 16].to_vec())
                .collect();
            let unary: Vec<Vec<f32>> = (0..slots)
                .map(|s| out.unary_logits[s * 16..(s + 1) * 16].to_vec())
                .collect();
            let p_dir = walk_lattice(anchor, &cand_ids, &unary, &out.pair_scores, 0.0, &[]);

            eprintln!(
                "GATE M2 [M{}] step={step_idx} (ctx={}, wh={}): mlx={:?} dir={:?}",
                if use_m4 { 4 } else { 3 },
                ring_dir.ctx_len,
                ring_dir.write_head,
                p_mlx.tokens,
                p_dir.tokens,
            );
            assert_eq!(
                p_dir.tokens,
                p_mlx.tokens,
                "M{} step {step_idx} greedy tokens mismatch",
                if use_m4 { 4 } else { 3 }
            );
            assert_eq!(
                p_dir.candidate_ids[0][0],
                p_mlx.candidate_ids[0][0],
                "M{} step {step_idx} top1 mismatch",
                if use_m4 { 4 } else { 3 }
            );

            if let (Some(snap), Some(before)) = (snap_before, snap_k0_before) {
                let mut restored = draft.new_ring();
                restored.restore(&snap);
                let after = restored.layers[0].keys.as_ref().unwrap().to_vec_f32()?;
                assert_eq!(
                    after, before,
                    "DFlashKvSnap CoW violated on in-place scatter!"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn dflash_direct_fitq_int8row_plain8_and_f16_norms_parity() -> Result<(), ModelError> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = oxil_backend::require_metal_backend!();
    let f16_ref = backend.zeros_f16(&[1])?;
    let mut rng = 0xF170_DF16_9911u64;
    let n_q = 8usize;
    let n_kv = 1usize;
    let d = 128usize;
    let hidden = n_q * d; // 1024
    let inter = 256usize;
    let rank = 32usize;
    let vocab = 128usize;
    let block_size = 8usize;
    let max_ctx = 16usize;

    let cfg = DFlashConfig {
        hidden_size: hidden,
        vocab_size: vocab,
        num_hidden_layers: 1,
        intermediate_size: inter,
        num_attention_heads: n_q,
        num_key_value_heads: n_kv,
        head_dim: d,
        sliding_window: max_ctx + block_size,
        is_causal: true,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        block_size,
        target_layer_ids: vec![0],
        mask_token_id: 2,
        conv_kernel_size: 2,
        conv_group_size: 16,
        selector_rank: rank,
        selector_top_k: 16,
        output_multiplier: 1.0,
        final_logit_softcapping: None,
    };

    let qkv_w = rand_like(
        &backend,
        &mut rng,
        &[(n_q + 2 * n_kv) * d, hidden],
        0.05,
        &f16_ref,
    )?;
    let kv_w = backend.slice(
        &qkv_w,
        &[(n_q * d) as i32, 0],
        &[((n_q + 2 * n_kv) * d) as i32, hidden as i32],
    )?;
    let o_w = rand_like(&backend, &mut rng, &[hidden, hidden], 0.05, &f16_ref)?;
    let gu_w = rand_like(&backend, &mut rng, &[2 * inter, hidden], 0.05, &f16_ref)?;
    let dn_w = rand_like(&backend, &mut rng, &[hidden, inter], 0.05, &f16_ref)?;
    let layer = DFlashDecoderLayer {
        input_layernorm: rand_like(&backend, &mut rng, &[hidden], 0.5, &f16_ref)?,
        post_attention_layernorm: rand_like(&backend, &mut rng, &[hidden], 0.5, &f16_ref)?,
        attention_conv: None,
        mlp_conv: None,
        qkv_proj: maybe_quantize_linear(&backend, qkv_w, true)?,
        kv_proj: maybe_quantize_linear(&backend, kv_w, true)?,
        o_proj: maybe_quantize_linear(&backend, o_w, true)?,
        q_norm: rand_like(&backend, &mut rng, &[d], 0.5, &f16_ref)?,
        k_norm: rand_like(&backend, &mut rng, &[d], 0.5, &f16_ref)?,
        gate_up_proj: maybe_quantize_linear(&backend, gu_w, true)?,
        down_proj: maybe_quantize_linear(&backend, dn_w, true)?,
    };
    let selector = CandidateSelector {
        rank,
        top_k: 16,
        output_multiplier: 1.0,
        softcap: None,
        hidden_projection: LinearWeights::Dense(rand_like(
            &backend,
            &mut rng,
            &[rank, hidden],
            0.05,
            &f16_ref,
        )?),
        predecessor_codebook: rand_like(&backend, &mut rng, &[vocab, rank], 0.2, &f16_ref)?,
        successor_codebook: rand_like(&backend, &mut rng, &[vocab, rank], 0.2, &f16_ref)?,
    };
    let draft = DFlash2DraftModel {
        attn_scale: (d as f32).powf(-0.5),
        config: cfg.clone(),
        tap_mode: DFlashTapMode::PostNextHcMix,
        quantized_q8: true,
        fc: LinearWeights::Dense(rand_like(
            &backend,
            &mut rng,
            &[hidden, hidden],
            0.05,
            &f16_ref,
        )?),
        hidden_norm: rand_like(&backend, &mut rng, &[hidden], 0.5, &f16_ref)?,
        layers: vec![layer],
        norm: rand_like(&backend, &mut rng, &[hidden], 0.5, &f16_ref)?,
        selector,
        mask_tiled_cache: OnceLock::new(),
        direct_plan: Mutex::new(None),
    };

    // Target `embed_tokens` as FITQ `Int8Row`, `lm_head` as FITQ `Plain8` (rot_in=128, rot_out=1).
    let emb_u8: Vec<u8> = (0..vocab * hidden)
        .map(|i| ((i.wrapping_mul(37) + 19) & 0xFF) as u8)
        .collect();
    let emb_rs: Vec<f32> = (0..vocab).map(|i| 0.001 + (i as f32) * 1e-5).collect();
    let emb_w = EmbeddingWeights::Int8Row {
        q: backend.tensor_from_raw_bytes(
            &emb_u8,
            &TensorShape::new(vec![vocab, hidden]),
            oxil_backend::RawDType::U8,
        )?,
        rscale: backend.tensor_from_f32(&emb_rs, &TensorShape::new(vec![vocab]))?,
    };
    let lm_u8: Vec<u8> = (0..vocab * hidden)
        .map(|i| ((i.wrapping_mul(53) + 7) & 0xFF) as u8)
        .collect();
    let lm_rs: Vec<f32> = (0..vocab)
        .map(|i| {
            let h = (i.wrapping_mul(2_654_435_761) >> 24) & 0xFF;
            0.005 + (h as f32) * 1e-4
        })
        .collect();
    let lm_is_bytes: Vec<u8> = (0..hidden / 32)
        .flat_map(|i| 0xA5A5_5A5Au32.rotate_left(i as u32).to_le_bytes())
        .collect();
    let lm_w = LinearWeights::Plain8(Box::new(crate::fitq::Plain8Linear {
        out_features: vocab,
        in_features: hidden,
        rot_in: 128,
        rot_out: 1,
        q: backend.tensor_from_raw_bytes(
            &lm_u8,
            &TensorShape::new(vec![vocab, hidden]),
            oxil_backend::RawDType::U8,
        )?,
        rscale: backend.tensor_from_f32(&lm_rs, &TensorShape::new(vec![vocab]))?,
        isign: Some(backend.tensor_from_raw_bytes(
            &lm_is_bytes,
            &TensorShape::new(vec![hidden / 128, 4]),
            oxil_backend::RawDType::U32,
        )?),
        osign: None,
        isign_digest: [0; 32],
    }));

    let emb_desc = inspect_embedding(&backend, &emb_w, hidden)?.unwrap();
    let lm_desc = inspect_linear(&backend, &lm_w)?.unwrap();
    assert_eq!(emb_desc.kind, 4);
    assert_eq!(lm_desc.kind, 3);

    let hn = inspect_tensor_aligned(&backend, &draft.hidden_norm)?
        .unwrap()
        .0;
    let nm = inspect_tensor_aligned(&backend, &draft.norm)?.unwrap().0;
    let pcb = inspect_tensor_aligned(&backend, &draft.selector.predecessor_codebook)?
        .unwrap()
        .0;
    let scb = inspect_tensor_aligned(&backend, &draft.selector.successor_codebook)?
        .unwrap()
        .0;
    let l0 = &draft.layers[0];
    let plan = DFlashPlanDesc {
        hidden_size: hidden as u32,
        vocab_size: vocab as u32,
        intermediate_size: inter as u32,
        num_heads: n_q as u32,
        num_kv_heads: n_kv as u32,
        head_dim: d as u32,
        block_size: block_size as u32,
        mask_token_id: cfg.mask_token_id,
        selector_rank: rank as u32,
        selector_top_k: 16,
        rope_theta: cfg.rope_theta,
        rms_norm_eps: cfg.rms_norm_eps,
        output_multiplier: 1.0,
        softcap: 0.0,
        is_causal: true,
        norms_is_f16: true,
        embed_tokens: emb_desc,
        lm_head: lm_desc,
        fc: inspect_linear(&backend, &draft.fc)?.unwrap(),
        hidden_norm_buf: hn.mtl_buf,
        hidden_norm_off: hn.offset,
        norm_buf: nm.mtl_buf,
        norm_off: nm.offset,
        sel_hidden_proj: inspect_linear(&backend, &draft.selector.hidden_projection)?.unwrap(),
        sel_pred_cb_buf: pcb.mtl_buf,
        sel_pred_cb_off: pcb.offset,
        sel_succ_cb_buf: scb.mtl_buf,
        sel_succ_cb_off: scb.offset,
        layers: vec![DFlashLayerDesc {
            input_ln_buf: inspect_tensor_aligned(&backend, &l0.input_layernorm)?
                .unwrap()
                .0
                .mtl_buf,
            input_ln_off: inspect_tensor_aligned(&backend, &l0.input_layernorm)?
                .unwrap()
                .0
                .offset,
            post_attn_ln_buf: inspect_tensor_aligned(&backend, &l0.post_attention_layernorm)?
                .unwrap()
                .0
                .mtl_buf,
            post_attn_ln_off: inspect_tensor_aligned(&backend, &l0.post_attention_layernorm)?
                .unwrap()
                .0
                .offset,
            q_norm_buf: inspect_tensor_aligned(&backend, &l0.q_norm)?
                .unwrap()
                .0
                .mtl_buf,
            q_norm_off: inspect_tensor_aligned(&backend, &l0.q_norm)?
                .unwrap()
                .0
                .offset,
            k_norm_buf: inspect_tensor_aligned(&backend, &l0.k_norm)?
                .unwrap()
                .0
                .mtl_buf,
            k_norm_off: inspect_tensor_aligned(&backend, &l0.k_norm)?
                .unwrap()
                .0
                .offset,
            attn_conv: inspect_conv(&backend, None, hidden)?.unwrap(),
            mlp_conv: inspect_conv(&backend, None, hidden)?.unwrap(),
            qkv_proj: inspect_linear(&backend, &l0.qkv_proj)?.unwrap(),
            kv_proj: inspect_linear(&backend, &l0.kv_proj)?.unwrap(),
            o_proj: inspect_linear(&backend, &l0.o_proj)?.unwrap(),
            gate_up_proj: inspect_linear(&backend, &l0.gate_up_proj)?.unwrap(),
            down_proj: inspect_linear(&backend, &l0.down_proj)?.unwrap(),
        }],
    };

    let anchor = TokenId(5);
    let taps = rand_like(&backend, &mut rng, &[1, 3, hidden], 0.1, &f16_ref)?;
    let mut ring_mlx = draft.new_ring();
    draft.append_context_hidden(&backend, &taps, &mut ring_mlx)?;
    let bi = to_i32(block_size)?;
    let hi = to_i32(hidden)?;
    let pos_offset = to_i32(ring_mlx.seq_pos)?;
    let a_row = backend.reshape(
        &emb_w.forward_single(&backend, anchor.0 as i32)?,
        &[1, 1, hi],
    )?;
    let m_row = backend.reshape(
        &emb_w.forward_single(&backend, cfg.mask_token_id as i32)?,
        &[1, 1, hi],
    )?;
    let mut hidden_t = backend.concat2(&a_row, &backend.tile(&m_row, &[1, bi - 1, 1])?, 1)?;
    hidden_t = backend.cast_like(&hidden_t, &f16_ref)?;
    let attn_scale = (d as f32).powf(-0.5);
    hidden_t = draft.layers[0].forward_block(
        &backend,
        &hidden_t,
        &ring_mlx.layers[0],
        ring_mlx.ctx_len,
        &cfg,
        attn_scale,
        pos_offset,
    )?;
    let normed = backend.rms_norm(&hidden_t, &draft.norm, cfg.rms_norm_eps)?;
    let prop = backend.slice(&normed, &[0, 1, 0], &[1, bi, hi])?;
    let logits = lm_w.forward_qmm(&backend, &prop)?;
    let p_mlx = draft
        .selector
        .select_path(&backend, &logits, &prop, anchor, 0.0, &[], 0, 0)?;

    let mut ring_dir = draft.new_ring();
    let kz = backend.zeros_f16(&[1, n_kv as i32, max_ctx as i32, d as i32])?;
    let vz = backend.zeros_f16(&[1, n_kv as i32, max_ctx as i32, d as i32])?;
    let mut ev = backend.eval_batch();
    ev.push(&kz);
    ev.push(&vz);
    ev.eval()?;
    ring_dir.layers[0].keys = Some(kz);
    ring_dir.layers[0].values = Some(vz);
    let ki = backend.inspect_metal_buf(ring_dir.layers[0].keys.as_ref().unwrap())?;
    let vi = backend.inspect_metal_buf(ring_dir.layers[0].values.as_ref().unwrap())?;
    let ti = backend.inspect_metal_buf(&taps)?;
    backend.sync_for_metal();

    let out = oxil_metal::dflash_step(
        &plan,
        Some(ti.raw),
        true,
        3,
        0,
        0,
        &[ki.raw.mtl_buf],
        &[ki.raw.offset],
        &[vi.raw.mtl_buf],
        &[vi.raw.offset],
        true,
        max_ctx as u32,
        3,
        anchor.0,
        3,
        0,
        0,
        vocab as u32,
        false,
        false,
    )
    .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let slots = cfg.num_proposals();
    let cand_ids: Vec<Vec<u32>> = (0..slots)
        .map(|s| out.cand_ids[s * 16..(s + 1) * 16].to_vec())
        .collect();
    let unary: Vec<Vec<f32>> = (0..slots)
        .map(|s| out.unary_logits[s * 16..(s + 1) * 16].to_vec())
        .collect();
    let p_dir = walk_lattice(anchor, &cand_ids, &unary, &out.pair_scores, 0.0, &[]);
    assert_eq!(
        p_dir.tokens, p_mlx.tokens,
        "DFlash2 Direct FITQ (Int8Row + Plain8 + F16 norms) diverged from MLX"
    );
    Ok(())
}
