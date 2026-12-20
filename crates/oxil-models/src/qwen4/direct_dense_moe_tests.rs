#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

//! Direct Metal 3/4 parity tests for:
//! - Case 1: affine routed MoE + unquantized Dense BF16 `shared_expert` with `sh_ni != ni`.
//! - Case 2a: 100% unquantized Dense BF16 Qwen4 (`SwitchLinearWeights::Dense`, `ni = 512` fast path).
//! - Case 2b: 100% unquantized Dense F16 Qwen4 (`act_is_f16 = true`, `wf16 = true`, `ni = 128`, `sh_ni = 192`).
//! - Case 2c: Mixed routed MoE (Q4 `gate_up` + Dense BF16 `down`, `ni = 1024` `down_gen_fast<0>`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, MlxBackend, TensorShape, TokenId, require_metal_backend};
use serde_json::{Value, json};

use crate::qwen4::spec_tree::{SpecTreePlan, linear_parents};
use crate::qwen4::{
    DFlashTapMode, KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking,
    ResolvedVisionMode, compute_logit_oracle_metrics,
};

struct TestRng(u64);
impl TestRng {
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
    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32() * scale).collect()
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    (u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = ((u >> 23) & 0xFF).cast_signed() - 127;
    let mant = u & 0x007F_FFFF;
    if exp < -14 {
        return sign;
    }
    if exp > 15 {
        return sign | 0x7BFF;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = ((mant + 0x1000) >> 13) as u16;
    sign | h_exp.wrapping_add(h_mant)
}

struct MiniSt {
    entries: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
    rng: TestRng,
    use_f16: bool,
}

impl MiniSt {
    fn new(seed: u64, use_f16: bool) -> Self {
        Self {
            entries: BTreeMap::new(),
            rng: TestRng::new(seed),
            use_f16,
        }
    }

    fn push_act(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = if self.use_f16 {
                f32_to_f16_bits(v)
            } else {
                f32_to_bf16_bits(v)
            };
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let dt = if self.use_f16 { "F16" } else { "BF16" };
        self.entries.insert(name.into(), (dt, shape, bytes));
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

    fn push_rand(&mut self, name: String, shape: Vec<usize>, sc: f32) {
        let len: usize = shape.iter().product();
        let vals = self.rng.vec(len, sc);
        self.push_act(name, shape, &vals);
    }

    fn push_const(&mut self, name: String, shape: Vec<usize>, val: f32) {
        let len: usize = shape.iter().product();
        self.push_act(name, shape, &vec![val; len]);
    }

    fn push_affine(
        &mut self,
        backend: &MlxBackend,
        prefix: &str,
        shape: Vec<usize>,
        bits: i32,
        gs: i32,
        sc: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let len: usize = shape.iter().product();
        let vals = self.rng.vec(len, sc);
        let raw = backend.tensor_from_f32(&vals, &TensorShape::new(shape))?;
        let raw_bf = backend.cast_bf16(&raw)?;
        let qa = backend.quantize_affine(&raw_bf, gs, bits)?;
        let w_elems: usize = qa.weight.shape().iter().product();
        let w_u32: Vec<u32> = backend
            .reshape(&qa.weight, &[i32::try_from(w_elems)?])?
            .to_vec_i64()?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        self.push_u32(format!("{prefix}.weight"), qa.weight.shape(), &w_u32);
        self.push_act(
            format!("{prefix}.scales"),
            qa.scales.shape(),
            &qa.scales.to_vec_f32()?,
        );
        self.push_act(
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

#[derive(Clone, Copy)]
enum MoeBuildMode {
    /// Affine Q4 routed MoE + unquantized Dense BF16 `shared_expert` with `sh_ni != ni`.
    AffineRoutedDenseShared,
    /// 100% unquantized Dense BF16/F16 checkpoint (`experts.gate_up_proj` + `experts.down_proj`).
    AllDense,
    /// Mixed routed MoE: Q4 `gate_up` + Dense BF16 `down_proj` + Dense BF16 `shared_expert`.
    MixedQ4GuDenseDown,
}

fn build_variant_qwen4(
    backend: &MlxBackend,
    dir: &Path,
    seed: u64,
    mode: MoeBuildMode,
    use_f16: bool,
    ni: usize,
    sh_ni: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let num_layers = 4usize;
    let (h, hc, lr, vocab, ne, top_k) = (256usize, 4, 128, 128, 4, 2);
    let (hk, hv, gdn_d, conv_k) = (2usize, 2, 128, 4);
    let (ple_dim, ple_shards) = (128usize, 2);
    let (fn_heads, fn_kv, fhd, fidx_h, fidx_d) = (8usize, 1, 256, 4, 128);
    let all_dense = matches!(mode, MoeBuildMode::AllDense);

    let mut st = MiniSt::new(seed, use_f16);
    let mut q_over = serde_json::Map::new();

    if all_dense {
        st.push_rand(
            "language_model.model.embed_tokens.weight".into(),
            vec![vocab, h],
            0.25,
        );
        st.push_rand("language_model.lm_head.weight".into(), vec![vocab, h], 0.2);
    } else {
        st.push_affine(
            backend,
            "language_model.model.embed_tokens",
            vec![vocab, h],
            4,
            64,
            0.04,
        )?;
        st.push_affine(
            backend,
            "language_model.lm_head",
            vec![vocab, h],
            8,
            64,
            0.2,
        )?;
        q_over.insert(
            "language_model.lm_head".into(),
            json!({ "bits": 8, "group_size": 64, "mode": "affine" }),
        );
    }

    let add_hc = |st: &mut MiniSt, p: &str, combine: bool| {
        st.push_const(format!("{p}.hc_norm.weight"), vec![hc * h], 0.0);
        st.push_rand(
            format!("{p}.input_mix_weight_down.weight"),
            vec![lr, hc * h],
            0.02,
        );
        st.push_rand(
            format!("{p}.input_mix_weight_up.weight"),
            vec![hc * h, lr],
            0.02,
        );
        if combine {
            st.push_rand(
                format!("{p}.block_inject_weight.weight"),
                vec![hc, hc * h],
                0.02,
            );
        }
    };
    add_hc(
        &mut st,
        "language_model.model.hyper_connection_mixer",
        false,
    );

    let push_lin = |st: &mut MiniSt,
                    prefix: &str,
                    r: usize,
                    c: usize|
     -> Result<(), Box<dyn std::error::Error>> {
        if all_dense {
            st.push_rand(format!("{prefix}.weight"), vec![r, c], 0.04);
            Ok(())
        } else {
            st.push_affine(backend, prefix, vec![r, c], 4, 64, 0.04)
        }
    };

    for idx in 0..num_layers {
        let lp = format!("language_model.model.layers.{idx}");
        add_hc(&mut st, &format!("{lp}.attn_hyper_connection"), true);
        add_hc(&mut st, &format!("{lp}.mlp_hyper_connection"), true);

        if idx == 1 {
            for sh in 0..ple_shards {
                let sp = format!("{lp}.ple.ple_embedding.ngram_embedding.shards.{sh}");
                if all_dense {
                    st.push_rand(format!("{sp}.weight"), vec![256, ple_dim / 4], 0.04);
                } else {
                    st.push_affine(backend, &sp, vec![256, ple_dim / 4], 4, 32, 0.04)?;
                    q_over.insert(sp, json!({ "bits": 4, "group_size": 32, "mode": "affine" }));
                }
            }
            push_lin(&mut st, &format!("{lp}.ple.key_proj"), hc * h, ple_dim)?;
            push_lin(&mut st, &format!("{lp}.ple.value_proj"), h, ple_dim)?;
            for nk in ["norm_key", "norm_query", "norm_conv"] {
                st.push_const(format!("{lp}.ple.{nk}.weight"), vec![h], 0.0);
            }
            st.push_rand(format!("{lp}.ple.conv1d.weight"), vec![hc * h, 1, 2], 0.05);
        }

        if idx % 4 == 2 {
            let qsa_projs = [
                ("q_proj", fn_heads * fhd * 2, h),
                ("k_proj", fn_kv * fhd, h),
                ("v_proj", fn_kv * fhd, h),
                ("indexer.index_qk_proj", (fidx_h + 1) * fidx_d, h),
                ("o_proj", h, fn_heads * fhd),
            ];
            for (nm, r, c) in qsa_projs {
                push_lin(&mut st, &format!("{lp}.self_attn.{nm}"), r, c)?;
            }
            for (nm, d) in [
                ("q_norm", fhd),
                ("k_norm", fhd),
                ("indexer.q_layernorm", fidx_d),
                ("indexer.k_layernorm", fidx_d),
            ] {
                st.push_const(format!("{lp}.self_attn.{nm}.weight"), vec![d], 0.0);
            }
        } else {
            let (cd, zd) = ((2 * hk + hv) * gdn_d, hv * gdn_d);
            push_lin(&mut st, &format!("{lp}.linear_attn.in_proj_qkv"), cd, h)?;
            push_lin(&mut st, &format!("{lp}.linear_attn.in_proj_z"), zd, h)?;
            st.push_rand(
                format!("{lp}.linear_attn.in_proj_b.weight"),
                vec![hv, h],
                0.02,
            );
            st.push_rand(
                format!("{lp}.linear_attn.in_proj_a.weight"),
                vec![hv, h],
                0.02,
            );
            st.push_rand(
                format!("{lp}.linear_attn.conv1d.weight"),
                vec![cd, 1, conv_k],
                0.05,
            );
            st.push_f32(format!("{lp}.linear_attn.A_log"), vec![hv], &vec![-1.0; hv]);
            st.push_const(format!("{lp}.linear_attn.dt_bias"), vec![hv], 0.1);
            st.push_const(format!("{lp}.linear_attn.norm.weight"), vec![gdn_d], 1.0);
            push_lin(&mut st, &format!("{lp}.linear_attn.out_proj"), h, zd)?;
        }

        // Scale router weights to `0.60` so synthetic `H = 256` router logits have realistic
        // trained-model spread (avoiding 1-BF16-ULP top-2/top-3 knife-edge ties across
        // Apple7/8/9/10 MMA rounding orders while still exercising all 4 experts & both buckets).
        st.push_rand(format!("{lp}.mlp.gate.weight"), vec![ne, h], 0.60);
        st.push_rand(
            format!("{lp}.mlp.shared_expert_gate.weight"),
            vec![1, h],
            0.05,
        );
        st.push_rand(
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            vec![sh_ni, h],
            0.04,
        );
        st.push_rand(
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
            vec![sh_ni, h],
            0.04,
        );
        st.push_rand(
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
            vec![h, sh_ni],
            0.04,
        );

        match mode {
            MoeBuildMode::AffineRoutedDenseShared => {
                for (nm, r, c) in [
                    ("gate_proj", ni, h),
                    ("up_proj", ni, h),
                    ("down_proj", h, ni),
                ] {
                    st.push_affine(
                        backend,
                        &format!("{lp}.mlp.switch_mlp.{nm}"),
                        vec![ne, r, c],
                        4,
                        64,
                        0.04,
                    )?;
                }
            }
            MoeBuildMode::AllDense => {
                st.push_rand(
                    format!("{lp}.mlp.experts.gate_up_proj"),
                    vec![ne, 2 * ni, h],
                    0.04,
                );
                st.push_rand(format!("{lp}.mlp.experts.down_proj"), vec![ne, h, ni], 0.04);
            }
            MoeBuildMode::MixedQ4GuDenseDown => {
                for nm in ["gate_proj", "up_proj"] {
                    st.push_affine(
                        backend,
                        &format!("{lp}.mlp.switch_mlp.{nm}"),
                        vec![ne, ni, h],
                        4,
                        64,
                        0.04,
                    )?;
                }
                st.push_rand(
                    format!("{lp}.mlp.switch_mlp.down_proj.weight"),
                    vec![ne, h, ni],
                    0.04,
                );
            }
        }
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
    let mut cfg = json!({
        "model_type": "qwen4_moe",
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
            "shared_expert_intermediate_size": sh_ni,
            "indexer_n_heads": fidx_h,
            "indexer_head_dim": fidx_d,
            "indexer_budget": 128,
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
    if !all_dense {
        let mut quant_obj = serde_json::Map::new();
        quant_obj.insert("bits".into(), json!(4));
        quant_obj.insert("group_size".into(), json!(64));
        quant_obj.insert("mode".into(), json!("affine"));
        for (k, v) in q_over {
            quant_obj.insert(k, v);
        }
        cfg.as_object_mut()
            .ok_or("config root must be object")?
            .insert("quantization".into(), Value::Object(quant_obj));
    }
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    st.write_to(&dir.join("model.safetensors"))?;
    Ok(())
}

fn assert_logit_parity(
    backend: &MlxBackend,
    cand: &oxil_backend::Tensor,
    reference: &oxil_backend::Tensor,
    context: &str,
) -> Result<(f64, f32), Box<dyn std::error::Error>> {
    let m = compute_logit_oracle_metrics(backend, cand, reference)?;
    let mut ref_vals = reference.to_vec_f32()?;
    ref_vals.sort_by(|a, b| b.total_cmp(a));
    let top_gap = (ref_vals[0] - ref_vals[1]).abs();
    assert!(
        m.kl_fwd < 2e-4 && m.kl_rev < 2e-4 && m.max_abs_logit_diff < 4e-2 && m.top5_overlap >= 4,
        "{context} diverged: {m:?} (top_gap={top_gap:.5})"
    );
    if top_gap > 2.0 * m.max_abs_logit_diff {
        assert!(
            m.top1_match,
            "{context} top1 flipped despite clear gap={top_gap:.5}: {m:?}"
        );
    }
    Ok((m.kl_fwd, m.max_abs_logit_diff))
}

fn verify_direct_vs_mlx(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    tag: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let prompt: Vec<TokenId> = (1u32..=16).map(TokenId).collect();
    let mut c_mlx = model.new_cache_reserved(backend, KvQuantMode::Bf16, 64)?;
    let mut c_dir = model.new_cache_reserved(backend, KvQuantMode::Bf16, 64)?;
    let _ = model.forward(backend, &prompt, &mut c_mlx)?;
    let _ = model.forward(backend, &prompt, &mut c_dir)?;

    // 1. L=1 decode (tests `skip_shared=1` without `down_combine_l1`, `gu_small` & `down_small`).
    for &tok in &[TokenId(5), TokenId(19)] {
        let (ref_l, _) = model.forward_decode_reference_one(backend, tok, &mut c_mlx, false)?;
        let (dir_l, _) = model.forward_decode_one_audited(backend, tok, &mut c_dir, false)?;
        assert!(
            model.direct_metal_ready(),
            "{tag}: direct Metal plan was declined: {:?}",
            model.direct_metal_decline_reason()
        );
        let _ = assert_logit_parity(backend, &dir_l, &ref_l, &format!("{tag} L=1 tok={}", tok.0))?;
    }

    // 2. L=8 linear verify (tests `gu_big` / `down_big` MMA + `separate_shared` L=8).
    let blk8: Vec<TokenId> = [7u32, 13, 21, 35, 48, 62, 74, 91]
        .into_iter()
        .map(TokenId)
        .collect();
    let (mlx_l8, _, mlx_st8, _) = model.forward_verify_batch_tapped(
        backend,
        &blk8,
        &mut c_mlx,
        &[],
        DFlashTapMode::PostNextHcMix,
    )?;
    model.commit_verify_state(backend, &mut c_mlx, mlx_st8, 4)?;
    let lin8 = linear_parents(blk8.len());
    let dir8 = model
        .try_forward_verify_direct(
            backend,
            &blk8,
            &lin8,
            &mut c_dir,
            &[],
            DFlashTapMode::PostNextHcMix,
            true,
            false,
        )?
        .ok_or_else(|| format!("{tag}: expected direct Metal L=8"))?;
    let dir_l8 = dir8.logits.as_ref().ok_or("missing L=8 logits")?;
    for t in 0..blk8.len() {
        let ti = i32::try_from(t)?;
        let v = i32::try_from(model.config().vocab_size)?;
        let dl = backend.slice(dir_l8, &[0, ti, 0], &[1, ti + 1, v])?;
        let ml = backend.slice(&mlx_l8, &[0, ti, 0], &[1, ti + 1, v])?;
        let _ = assert_logit_parity(backend, &dl, &ml, &format!("{tag} L=8 pos={t}"))?;
    }
    let _ =
        model.commit_verify_direct(backend, &mut c_dir, &dir8.state, &[0, 1, 2, 3], 0, false)?;

    // 3. L=14 tree verify (tests `gu_big16` / `down_big16` MMA + `separate_shared` L=14 + both
    //    full logits AND `need_logits = false` argmax).
    let tree_toks: Vec<TokenId> = (10u32..24).map(TokenId).collect();
    let tree_parents: Vec<i8> = vec![-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 2, 10, 11, 12];
    let tree_plan = SpecTreePlan::from_tree(tree_toks.clone(), tree_parents);
    let dir14_logits = model
        .try_forward_verify_direct(
            backend,
            &tree_plan.tokens,
            &tree_plan.parents,
            &mut c_dir,
            &[],
            DFlashTapMode::PostNextHcMix,
            true,
            false,
        )?
        .ok_or_else(|| format!("{tag}: expected direct Metal L=14 tree (logits)"))?;
    let dir14_argmax = model
        .try_forward_verify_direct(
            backend,
            &tree_plan.tokens,
            &tree_plan.parents,
            &mut c_dir,
            &[],
            DFlashTapMode::PostNextHcMix,
            false,
            false,
        )?
        .ok_or_else(|| format!("{tag}: expected direct Metal L=14 tree (argmax)"))?;
    let dir_l14 = dir14_logits.logits.as_ref().ok_or("missing L=14 logits")?;
    let v = i32::try_from(model.config().vocab_size)?;
    let mut max_kl = 0.0f64;
    let mut max_abs = 0.0f32;
    // Compare primary trunk (indices 0..10) against sequential libmlx L=1 reference!
    for (step, &tok) in tree_toks[..10].iter().enumerate() {
        let (ref_l, _) = model.forward_decode_reference_one(backend, tok, &mut c_mlx, false)?;
        let ti = i32::try_from(step)?;
        let dl = backend.slice(dir_l14, &[0, ti, 0], &[1, ti + 1, v])?;
        let (kl, abs_d) = assert_logit_parity(
            backend,
            &dl,
            &ref_l,
            &format!("{tag} L=14 tree trunk pos={step}"),
        )?;
        max_kl = max_kl.max(kl);
        max_abs = max_abs.max(abs_d);
        let dir_top1 = dir14_argmax.argmax_tokens[step] as usize;
        let dl_vals = dl.to_vec_f32()?;
        let best_dl = dl_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (best_dl - dl_vals[dir_top1]).abs() <= 2e-2,
            "{tag} L=14 fused/dense argmax pos={step} picked token {dir_top1} (val={}) vs max={best_dl}",
            dl_vals[dir_top1]
        );
    }
    eprintln!(
        "{tag}: PASS (L=1 + L=8 + L=14 tree + argmax; max_kl={max_kl:.3e}, max_abs={max_abs:.4e})"
    );
    Ok(())
}

#[test]
fn direct_qwen4_dense_shared_and_dense_routed_moe_exact_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let cases = [
        (
            "case1_q4_dense_shared_shni",
            MoeBuildMode::AffineRoutedDenseShared,
            false,
            128usize,
            192usize,
            ResolvedPleBacking::Mmap,
        ),
        (
            "case2a_all_dense_bf16_ni512",
            MoeBuildMode::AllDense,
            false,
            512usize,
            512usize,
            ResolvedPleBacking::Ram,
        ),
        (
            "case2b_all_dense_f16_ni128",
            MoeBuildMode::AllDense,
            true,
            128usize,
            192usize,
            ResolvedPleBacking::Ram,
        ),
        (
            "case2c_mixed_q4gu_densedn_ni1024",
            MoeBuildMode::MixedQ4GuDenseDown,
            false,
            1024usize,
            256usize,
            ResolvedPleBacking::Mmap,
        ),
    ];

    for (idx, (tag, mode, use_f16, ni, sh_ni, ple_backing)) in cases.into_iter().enumerate() {
        let dir = std::env::temp_dir().join(format!("oxil_dense_moe_{tag}_{stamp}"));
        build_variant_qwen4(
            &backend,
            &dir,
            0xD3A5_0190_0001u64 ^ (idx as u64 + 1),
            mode,
            use_f16,
            ni,
            sh_ni,
        )?;
        let model = Qwen4MoeModel::load_with_options(
            &dir,
            Qwen4LoadOptions {
                ple_backing,
                ple_row_cache_bytes: 1024 * 1024,
                vision_mode: ResolvedVisionMode::Off,
            },
        )?;
        verify_direct_vs_mlx(&backend, &model, tag)?;
        let _ = fs::remove_dir_all(&dir);
    }
    Ok(())
}
