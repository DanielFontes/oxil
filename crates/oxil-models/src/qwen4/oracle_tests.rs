#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::if_not_else
)]

//! Fast zero-swap numerical oracle tests for a synthetic 4-layer Affine Q4/Q8 `Qwen4MoeModel`:
//! proves `decode_one` vs unfused `libmlx` reference (per-layer `rel_l2` + FP32 KL),
//! `L=8` verify vs 8 sequential `L=1` reference steps, and `HotSessionSnapshot` CoW immutability.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, MlxBackend, TensorShape, TokenId, require_metal_backend};
use serde_json::{Value, json};

use crate::qwen4::{
    KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking, ResolvedVisionMode,
    compare_layer_traces, compute_logit_oracle_metrics,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

struct StBuilder {
    entries: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
}

impl StBuilder {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    fn push_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16;
            bytes.extend_from_slice(&(bits as u16).to_le_bytes());
        }
        self.entries.insert(name.into(), ("BF16", shape, bytes));
    }

    fn push_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.entries.insert(name.into(), ("F32", shape, bytes));
    }

    fn push_u32(&mut self, name: impl Into<String>, shape: Vec<usize>, words: &[u32]) {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.entries.insert(name.into(), ("U32", shape, bytes));
    }

    fn push_affine_2d(
        &mut self,
        backend: &MlxBackend,
        rng: &mut Rng,
        prefix: &str,
        rows: usize,
        cols: usize,
        bits: i32,
        group_size: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = backend.tensor_from_f32(
            &rand_vec(rng, rows * cols, 0.04),
            &TensorShape::new(vec![rows, cols]),
        )?;
        let raw_bf = backend.cast_bf16(&raw)?;
        let qa = backend.quantize_affine(&raw_bf, group_size, bits)?;
        let w_elems: usize = qa.weight.shape().iter().product();
        let w_u32: Vec<u32> = backend
            .reshape(&qa.weight, &[i32::try_from(w_elems)?])?
            .to_vec_i64()?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        self.push_u32(format!("{prefix}.weight"), qa.weight.shape(), &w_u32);
        self.push_bf16(
            format!("{prefix}.scales"),
            qa.scales.shape(),
            &qa.scales.to_vec_f32()?,
        );
        self.push_bf16(
            format!("{prefix}.biases"),
            qa.biases.shape(),
            &qa.biases.to_vec_f32()?,
        );
        Ok(())
    }

    fn push_affine_switch_3d(
        &mut self,
        backend: &MlxBackend,
        rng: &mut Rng,
        prefix: &str,
        ne: usize,
        rows: usize,
        cols: usize,
        bits: i32,
        group_size: i32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let raw = backend.tensor_from_f32(
            &rand_vec(rng, ne * rows * cols, 0.04),
            &TensorShape::new(vec![ne, rows, cols]),
        )?;
        let raw_bf = backend.cast_bf16(&raw)?;
        let qa = backend.quantize_affine(&raw_bf, group_size, bits)?;
        let w_elems: usize = qa.weight.shape().iter().product();
        let w_u32: Vec<u32> = backend
            .reshape(&qa.weight, &[i32::try_from(w_elems)?])?
            .to_vec_i64()?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        self.push_u32(format!("{prefix}.weight"), qa.weight.shape(), &w_u32);
        self.push_bf16(
            format!("{prefix}.scales"),
            qa.scales.shape(),
            &qa.scales.to_vec_f32()?,
        );
        self.push_bf16(
            format!("{prefix}.biases"),
            qa.biases.shape(),
            &qa.biases.to_vec_f32()?,
        );
        Ok(())
    }

    fn write_to(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let mut hdr = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, (dtype, shape, bytes)) in &self.entries {
            let end = offset + bytes.len();
            hdr.insert(
                name.clone(),
                json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
            );
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr))?;
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        for (_, _, bytes) in self.entries.values() {
            file_bytes.extend_from_slice(bytes);
        }
        fs::write(path, file_bytes)?;
        Ok(())
    }
}

fn rand_vec(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32() * scale).collect()
}

pub(super) fn build_mini_affine_qwen4_layers(
    backend: &MlxBackend,
    dir: &Path,
    num_layers: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    build_mini_affine_qwen4_with_budget(backend, dir, num_layers, 128)
}

pub(super) fn build_mini_affine_qwen4_with_budget(
    backend: &MlxBackend,
    dir: &Path,
    num_layers: usize,
    indexer_budget: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let seed = if num_layers == 4 {
        0x04_0180_0001
    } else {
        0x04_0180_0001 ^ (num_layers as u64)
    };
    let mut rng = Rng::new(seed);
    let (h, hc, lr, vocab, ne, top_k, ni, ns) = (256usize, 4, 128, 128, 8, 2, 128, 128);
    let (hk, hv, gdn_d, conv_k) = (2usize, 2, 128, 4);
    let (ple_dim, ple_shards) = (128usize, 2);
    let (fn_heads, fn_kv, fhd, fidx_h, fidx_d) = (8usize, 1, 256, 4, 128);

    let mut st = StBuilder::new();
    let mut q_over = serde_json::Map::new();

    st.push_affine_2d(
        backend,
        &mut rng,
        "language_model.model.embed_tokens",
        vocab,
        h,
        4,
        64,
    )?;
    st.push_affine_2d(backend, &mut rng, "language_model.lm_head", vocab, h, 8, 64)?;
    q_over.insert(
        "language_model.lm_head".into(),
        json!({ "bits": 8, "group_size": 64, "mode": "affine" }),
    );

    let add_hc = |st: &mut StBuilder, rng: &mut Rng, p: &str, combine: bool| {
        st.push_bf16(
            format!("{p}.hc_norm.weight"),
            vec![hc * h],
            &vec![0.0; hc * h],
        );
        st.push_bf16(
            format!("{p}.input_mix_weight_down.weight"),
            vec![lr, hc * h],
            &rand_vec(rng, lr * hc * h, 0.02),
        );
        st.push_bf16(
            format!("{p}.input_mix_weight_up.weight"),
            vec![hc * h, lr],
            &rand_vec(rng, hc * h * lr, 0.02),
        );
        if combine {
            st.push_bf16(
                format!("{p}.block_inject_weight.weight"),
                vec![hc, hc * h],
                &rand_vec(rng, hc * hc * h, 0.02),
            );
        }
    };
    add_hc(
        &mut st,
        &mut rng,
        "language_model.model.hyper_connection_mixer",
        false,
    );

    for idx in 0..num_layers {
        let lp = format!("language_model.model.layers.{idx}");
        add_hc(
            &mut st,
            &mut rng,
            &format!("{lp}.attn_hyper_connection"),
            true,
        );
        add_hc(
            &mut st,
            &mut rng,
            &format!("{lp}.mlp_hyper_connection"),
            true,
        );

        if idx == 1 {
            let per_shard_rows = 256usize;
            let per_head_dim = ple_dim / 4;
            for sh in 0..ple_shards {
                let sp = format!("{lp}.ple.ple_embedding.ngram_embedding.shards.{sh}");
                st.push_affine_2d(backend, &mut rng, &sp, per_shard_rows, per_head_dim, 4, 32)?;
                q_over.insert(sp, json!({ "bits": 4, "group_size": 32, "mode": "affine" }));
            }
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.ple.key_proj"),
                hc * h,
                ple_dim,
                4,
                64,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.ple.value_proj"),
                h,
                ple_dim,
                4,
                64,
            )?;
            st.push_bf16(format!("{lp}.ple.norm_key.weight"), vec![h], &vec![0.0; h]);
            st.push_bf16(
                format!("{lp}.ple.norm_query.weight"),
                vec![h],
                &vec![0.0; h],
            );
            st.push_bf16(format!("{lp}.ple.norm_conv.weight"), vec![h], &vec![0.0; h]);
            st.push_bf16(
                format!("{lp}.ple.conv1d.weight"),
                vec![hc * h, 1, 2],
                &rand_vec(&mut rng, hc * h * 2, 0.05),
            );
        }

        if idx % 4 != 2 {
            let conv_dim = (2 * hk + hv) * gdn_d;
            let z_dim = hv * gdn_d;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.linear_attn.in_proj_qkv"),
                conv_dim,
                h,
                4,
                64,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.linear_attn.in_proj_z"),
                z_dim,
                h,
                4,
                64,
            )?;
            st.push_bf16(
                format!("{lp}.linear_attn.in_proj_b.weight"),
                vec![hv, h],
                &rand_vec(&mut rng, hv * h, 0.02),
            );
            st.push_bf16(
                format!("{lp}.linear_attn.in_proj_a.weight"),
                vec![hv, h],
                &rand_vec(&mut rng, hv * h, 0.02),
            );
            st.push_bf16(
                format!("{lp}.linear_attn.conv1d.weight"),
                vec![conv_dim, 1, conv_k],
                &rand_vec(&mut rng, conv_dim * conv_k, 0.05),
            );
            st.push_f32(format!("{lp}.linear_attn.A_log"), vec![hv], &vec![-1.0; hv]);
            st.push_bf16(
                format!("{lp}.linear_attn.dt_bias"),
                vec![hv],
                &vec![0.1; hv],
            );
            st.push_bf16(
                format!("{lp}.linear_attn.norm.weight"),
                vec![gdn_d],
                &vec![1.0; gdn_d],
            );
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.linear_attn.out_proj"),
                h,
                z_dim,
                4,
                64,
            )?;
        } else {
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.self_attn.q_proj"),
                fn_heads * fhd * 2,
                h,
                4,
                64,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.self_attn.k_proj"),
                fn_kv * fhd,
                h,
                4,
                64,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.self_attn.v_proj"),
                fn_kv * fhd,
                h,
                4,
                64,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.self_attn.indexer.index_qk_proj"),
                (fidx_h + 1) * fidx_d,
                h,
                4,
                64,
            )?;
            st.push_affine_2d(
                backend,
                &mut rng,
                &format!("{lp}.self_attn.o_proj"),
                h,
                fn_heads * fhd,
                4,
                64,
            )?;
            st.push_bf16(
                format!("{lp}.self_attn.q_norm.weight"),
                vec![fhd],
                &vec![0.0; fhd],
            );
            st.push_bf16(
                format!("{lp}.self_attn.k_norm.weight"),
                vec![fhd],
                &vec![0.0; fhd],
            );
            st.push_bf16(
                format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                vec![fidx_d],
                &vec![0.0; fidx_d],
            );
            st.push_bf16(
                format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                vec![fidx_d],
                &vec![0.0; fidx_d],
            );
        }

        st.push_bf16(
            format!("{lp}.mlp.gate.weight"),
            vec![ne, h],
            &rand_vec(&mut rng, ne * h, 0.05),
        );
        st.push_bf16(
            format!("{lp}.mlp.shared_expert_gate.weight"),
            vec![1, h],
            &rand_vec(&mut rng, h, 0.05),
        );
        st.push_affine_2d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.shared_expert.gate_proj"),
            ns,
            h,
            4,
            64,
        )?;
        st.push_affine_2d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.shared_expert.up_proj"),
            ns,
            h,
            4,
            64,
        )?;
        st.push_affine_2d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.shared_expert.down_proj"),
            h,
            ns,
            4,
            64,
        )?;
        st.push_affine_switch_3d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.switch_mlp.gate_proj"),
            ne,
            ni,
            h,
            4,
            64,
        )?;
        st.push_affine_switch_3d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.switch_mlp.up_proj"),
            ne,
            ni,
            h,
            4,
            64,
        )?;
        st.push_affine_switch_3d(
            backend,
            &mut rng,
            &format!("{lp}.mlp.switch_mlp.down_proj"),
            ne,
            h,
            ni,
            4,
            64,
        )?;
    }

    let mut quant_obj = serde_json::Map::new();
    quant_obj.insert("bits".into(), json!(4));
    quant_obj.insert("group_size".into(), json!(64));
    quant_obj.insert("mode".into(), json!("affine"));
    for (k, v) in q_over {
        quant_obj.insert(k, v);
    }

    let layer_types: Vec<&str> = (0..num_layers)
        .map(|i| {
            if i % 4 == 2 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let cfg = json!({
        "model_type": "qwen4_moe",
        "quantization": Value::Object(quant_obj),
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": h,
            "num_hidden_layers": num_layers,
            "layer_types": layer_types,
            "num_attention_heads": fn_heads,
            "num_key_value_heads": fn_kv,
            "head_dim": fhd,
            "partial_rotary_factor": 0.25,
            "num_experts": ne,
            "num_experts_per_tok": top_k,
            "norm_topk_prob": true,
            "hc_count": hc,
            "low_rank_dim": lr,
            "moe_intermediate_size": ni,
            "shared_expert_intermediate_size": ns,
            "indexer_n_heads": fidx_h,
            "indexer_head_dim": fidx_d,
            "indexer_budget": indexer_budget,
            "indexer_compress_ratio": 4,
            "max_position_embeddings": 4096,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_dim,
            "ple_conv_kernel_size": 2,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "split_ngram_parts": ple_shards,
            "ngram_vocab_size_base": 64,
            "seed": 42,
            "linear_num_key_heads": hk,
            "linear_num_value_heads": hv,
            "linear_key_head_dim": gdn_d,
            "linear_value_head_dim": gdn_d,
            "linear_conv_kernel_dim": conv_k
        }
    });
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    st.write_to(&dir.join("model.safetensors"))?;
    Ok(())
}

#[test]
fn affine_qwen4_numerical_oracle_decode_l8_and_cow_snapshot()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_oracle_v018_{stamp}"));
    build_mini_affine_qwen4_layers(&backend, &dir, 4)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Mmap,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    let prompt: Vec<TokenId> = (1u32..=24).map(TokenId).collect();
    let decode_toks: Vec<TokenId> = [5u32, 17, 42, 3, 99, 12, 64, 8]
        .into_iter()
        .map(TokenId)
        .collect();

    for kv_mode in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        let mut cache_ref = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let mut cache_cand = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let _ = model.forward(&backend, &prompt, &mut cache_ref)?;
        let _ = model.forward(&backend, &prompt, &mut cache_cand)?;

        // 1. L=1 fused decode vs unfused reference across 4 steps with full per-layer tracing.
        for &tok in &decode_toks[..4] {
            let (ref_logits, ref_layers) =
                model.forward_decode_reference_one(&backend, tok, &mut cache_ref, true)?;
            let (cand_logits, cand_layers) =
                model.forward_decode_one_audited(&backend, tok, &mut cache_cand, true)?;
            let metrics = compute_logit_oracle_metrics(&backend, &cand_logits, &ref_logits)?;
            let traces = compare_layer_traces(&cand_layers, &ref_layers)?;
            eprintln!(
                "  L=1 [{kv_mode:?}] tok={:<2} kl_fwd={:.2e} top1={}/{} l0={:.2e} l1={:.2e} l2={:.2e} l3={:.2e}",
                tok.0,
                metrics.kl_fwd,
                metrics.cand_top1,
                metrics.ref_top1,
                traces[0].rel_l2,
                traces[1].rel_l2,
                traces[2].rel_l2,
                traces[3].rel_l2,
            );
            assert!(
                metrics.kl_fwd < 5e-4 && metrics.kl_rev < 5e-4,
                "L=1 oracle KL too high ({kv_mode:?}, tok={}): {metrics:?}\ntraces={traces:#?}",
                tok.0
            );
            assert!(
                metrics.top1_match,
                "L=1 top1 mismatch ({kv_mode:?}): {metrics:?}"
            );
            assert!(
                metrics.top5_overlap >= 4,
                "L=1 top5 mismatch ({kv_mode:?}): {metrics:?}"
            );
            for tr in &traces {
                assert!(
                    tr.max_abs_diff < 2e-2,
                    "layer {} drift too high ({kv_mode:?}): {tr:?}",
                    tr.layer_idx
                );
            }
        }

        // 2. L=8 batched verify vs 8 sequential L=1 reference steps.
        let mut cache_l8_ref = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let mut cache_l8_cand = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let _ = model.forward(&backend, &prompt, &mut cache_l8_ref)?;
        let _ = model.forward(&backend, &prompt, &mut cache_l8_cand)?;

        let l8_logits =
            model.forward_verify_batch_oracle(&backend, &decode_toks, &mut cache_l8_cand)?;
        let vocab_i32 = i32::try_from(model.config().vocab_size)?;
        for (pos, &tok) in decode_toks.iter().enumerate() {
            let (ref_logits, _) =
                model.forward_decode_reference_one(&backend, tok, &mut cache_l8_ref, false)?;
            let p = i32::try_from(pos)?;
            let cand_pos = backend.slice(&l8_logits, &[0, p, 0], &[1, p + 1, vocab_i32])?;
            let metrics = compute_logit_oracle_metrics(&backend, &cand_pos, &ref_logits)?;
            assert!(
                metrics.kl_fwd < 5e-4 && metrics.kl_rev < 5e-4,
                "L=8 pos {pos} KL too high ({kv_mode:?}): {metrics:?}"
            );
            assert!(
                metrics.top1_match,
                "L=8 pos {pos} top1 mismatch ({kv_mode:?}): {metrics:?}"
            );
        }
    }

    // 3. HotSessionSnapshot CoW immutability: snapshot -> mutate cache -> restore -> bit-exact!
    let mut live_cache = model.new_cache_reserved(&backend, KvQuantMode::TurboQuant4, 64)?;
    let _ = model.forward(&backend, &prompt, &mut live_cache)?;
    live_cache.materialize(&backend)?;
    let snap = live_cache.snapshot_hot();
    let baseline = model
        .forward(&backend, &[decode_toks[0]], &mut live_cache)?
        .to_vec_f32()?;
    // Mutate live_cache further.
    for &tok in &decode_toks[1..6] {
        let _ = model.forward(&backend, &[tok], &mut live_cache)?;
    }
    live_cache.restore_hot(&snap);
    let replayed = model
        .forward(&backend, &[decode_toks[0]], &mut live_cache)?
        .to_vec_f32()?;
    assert_eq!(
        baseline, replayed,
        "HotSessionSnapshot was corrupted by subsequent live decode!"
    );

    // 4. SpecTree causality check: trunk_len=5, fork_idx=0 MUST match pure-linear trunk on pos 0..5
    //    AND match [tok0, alt0, alt1, alt2] on alt positions 5..8!
    for kv_mode in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        let mut c_lin = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let mut c_tree = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let _ = model.forward(&backend, &prompt, &mut c_lin)?;
        let _ = model.forward(&backend, &prompt, &mut c_tree)?;

        let lin_logits = model.forward_verify_batch_oracle(&backend, &decode_toks, &mut c_lin)?;
        let tree_plan = crate::qwen4::spec_tree::SpecTreePlan {
            tokens: decode_toks.clone(),
            trunk_len: 5,
            fork_idx: 0,
        };
        let (tree_logits, _, _, _) = model.forward_verify_tree_tapped(
            &backend,
            &tree_plan,
            &mut c_tree,
            &[],
            crate::qwen4::DFlashTapMode::LayerOutputMean,
        )?;
        let vocab_i32 = i32::try_from(model.config().vocab_size)?;
        for pos in 0..5usize {
            let p = i32::try_from(pos)?;
            let a = backend.slice(&tree_logits, &[0, p, 0], &[1, p + 1, vocab_i32])?;
            let b = backend.slice(&lin_logits, &[0, p, 0], &[1, p + 1, vocab_i32])?;
            let m = compute_logit_oracle_metrics(&backend, &a, &b)?;
            eprintln!(
                "SpecTree {kv_mode:?} pos={pos}: kl_fwd={:.3e} top1={} max_abs={:.4e}",
                m.kl_fwd, m.top1_match, m.max_abs_logit_diff
            );
            assert!(
                m.kl_fwd < 5e-4 && m.top1_match,
                "SpecTree trunk pos {pos} diverged ({kv_mode:?}): {m:?}"
            );
        }

        // Direct Metal SpecTree: trunk (0..5) matches linear AND alt branch (5..8) + 1-CB commit
        // matches sequential [tok0, alt0, alt1, alt2] + follow-up decode!
        let mut c_dir_tree = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let mut c_dir_alt = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let _ = model.forward(&backend, &prompt, &mut c_dir_tree)?;
        let _ = model.forward(&backend, &prompt, &mut c_dir_alt)?;
        let dir_tree = model
            .try_forward_verify_direct(
                &backend,
                &tree_plan.tokens,
                tree_plan.trunk_len,
                tree_plan.fork_idx,
                &mut c_dir_tree,
                &[],
                crate::qwen4::DFlashTapMode::LayerOutputMean,
                true,
                false,
            )?
            .ok_or("expected direct metal Qwen4 plan in oracle_tests")?;
        let dir_tree_logits = dir_tree
            .logits
            .as_ref()
            .ok_or("missing tree logits")?
            .clone();
        // Commit winning alt path [0, 5, 6, 7] via 1-CB GPU commit IMMEDIATELY after verify!
        let _ = model.commit_verify_direct(
            &backend,
            &mut c_dir_tree,
            &dir_tree.state,
            &[0, 5, 6, 7],
            0,
            false,
        )?;
        let follow_tree = model.forward_decode_one(&backend, TokenId(11), &mut c_dir_tree)?;

        let alt_seq = [
            decode_toks[0],
            decode_toks[5],
            decode_toks[6],
            decode_toks[7],
        ];
        let alt_logits = model.forward_verify_batch_oracle(&backend, &alt_seq, &mut c_dir_alt)?;
        let follow_alt = model.forward_decode_one(&backend, TokenId(11), &mut c_dir_alt)?;
        for (alt_i, tree_pos) in [0usize, 5, 6, 7].into_iter().enumerate() {
            let tp = i32::try_from(tree_pos)?;
            let ap = i32::try_from(alt_i)?;
            let a = backend.slice(&dir_tree_logits, &[0, tp, 0], &[1, tp + 1, vocab_i32])?;
            let b = backend.slice(&alt_logits, &[0, ap, 0], &[1, ap + 1, vocab_i32])?;
            let m = compute_logit_oracle_metrics(&backend, &a, &b)?;
            let bvec = b.to_vec_f32()?;
            let tie_ok = m.max_abs_logit_diff <= 4e-3
                && m.top5_overlap == 5
                && (bvec[m.ref_top1 as usize] - bvec[m.cand_top1 as usize]).abs() <= 3e-3;
            assert!(
                m.kl_fwd < 1e-5 && (m.top1_match || tie_ok),
                "Direct SpecTree alt pos {tree_pos} diverged ({kv_mode:?}): {m:?}"
            );
        }
        let fm = compute_logit_oracle_metrics(&backend, &follow_tree, &follow_alt)?;
        let follow_kl_max = match kv_mode {
            KvQuantMode::Bf16 => 1e-5,
            KvQuantMode::TurboQuant4 => 2e-4,
        };
        assert!(
            fm.kl_fwd < follow_kl_max && fm.top1_match,
            "Direct SpecTree post-commit follow-up diverged ({kv_mode:?}): {fm:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
