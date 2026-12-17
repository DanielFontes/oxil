#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

//! End-to-end Metal GPU integration test building a complete 4-layer `oQh` v2 `Qwen4MoeModel`
//! checkpoint on disk (GDN + PLE with distinct `tq_isign` + Full QSA + Trellis `t3`/`t3p5`/`t4`/`t6`
//! MoE), validating boot warmup coverage, prefill GEMM, `PLE mmap == ram`, and `L=8 == L=1` verify.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use oxil_backend::{ComputeBackend, MlxBackend, TensorShape, TokenId, require_metal_backend};
use serde_json::{Value, json};

use crate::fitq::{TrellisCode, repack_tile_words};
use crate::qwen4::{
    DFlashTapMode, KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking,
    ResolvedVisionMode,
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

    fn push_oqh_dense(
        &mut self,
        rng: &mut Rng,
        prefix: &str,
        code: TrellisCode,
        n_rows: usize,
        k_cols: usize,
        rot_in: usize,
        isign_override: Option<&[u32]>,
        oqh_map: &mut serde_json::Map<String, Value>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let n_tiles = (n_rows / 16) * (k_cols / 16);
        let canon: Vec<u32> = (0..n_tiles * code.tile_words())
            .map(|_| rng.next_u32())
            .collect();
        let repacked = repack_tile_words(&canon, n_rows, k_cols, code)?;
        let rscale: Vec<f32> = (0..n_rows)
            .map(|_| 0.002 + 0.002 * rng.next_f32().abs())
            .collect();
        let isign: Vec<u32> = match isign_override {
            Some(s) => s.to_vec(),
            None => (0..k_cols / 32).map(|_| rng.next_u32()).collect(),
        };
        let osign: Vec<u32> = (0..n_rows / 32).map(|_| rng.next_u32()).collect();
        self.push_u32(
            format!("{prefix}.tq_words"),
            vec![n_rows, k_cols * code.tile_words() / 256],
            &repacked,
        );
        self.push_f32(format!("{prefix}.tq_rscale"), vec![n_rows], &rscale);
        self.push_u32(
            format!("{prefix}.tq_isign"),
            vec![k_cols / rot_in, rot_in / 32],
            &isign,
        );
        self.push_u32(format!("{prefix}.tq_osign"), vec![n_rows / 128, 4], &osign);
        oqh_map.insert(prefix.to_owned(), json!({ "code": code.as_str() }));
        Ok(())
    }

    fn push_oqh_switch(
        &mut self,
        rng: &mut Rng,
        prefix: &str,
        code: TrellisCode,
        ne: usize,
        n_rows: usize,
        k_cols: usize,
        rot_in: usize,
        shared_isign: bool,
        oqh_map: &mut serde_json::Map<String, Value>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut all_words = Vec::new();
        let mut all_rs = Vec::with_capacity(ne * n_rows);
        let mut all_is = Vec::new();
        let mut all_os = Vec::new();
        let shared_is: Vec<u32> = (0..k_cols / 32).map(|_| rng.next_u32()).collect();
        for _ in 0..ne {
            let n_tiles = (n_rows / 16) * (k_cols / 16);
            let canon: Vec<u32> = (0..n_tiles * code.tile_words())
                .map(|_| rng.next_u32())
                .collect();
            all_words.extend_from_slice(&repack_tile_words(&canon, n_rows, k_cols, code)?);
            all_rs.extend((0..n_rows).map(|_| 0.002 + 0.002 * rng.next_f32().abs()));
            if !shared_isign {
                all_is.extend((0..k_cols / 32).map(|_| rng.next_u32()));
            }
            all_os.extend((0..n_rows / 32).map(|_| rng.next_u32()));
        }
        self.push_u32(
            format!("{prefix}.tq_words"),
            vec![ne, n_rows, k_cols * code.tile_words() / 256],
            &all_words,
        );
        self.push_f32(format!("{prefix}.tq_rscale"), vec![ne, n_rows], &all_rs);
        if shared_isign {
            self.push_u32(
                format!("{prefix}.tq_isign"),
                vec![k_cols / rot_in, rot_in / 32],
                &shared_is,
            );
        } else {
            self.push_u32(
                format!("{prefix}.tq_isign"),
                vec![ne, k_cols / rot_in, rot_in / 32],
                &all_is,
            );
        }
        self.push_u32(
            format!("{prefix}.tq_osign"),
            vec![ne, n_rows / 128, 4],
            &all_os,
        );
        oqh_map.insert(prefix.to_owned(), json!({ "code": code.as_str() }));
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

#[allow(clippy::too_many_lines)]
fn build_mini_oqh_v2_qwen4(
    backend: &MlxBackend,
    dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng::new(0x04_0942_0001);
    let (h, hc, lr, vocab, ne, top_k, ni, ns) = (256usize, 4, 128, 128, 8, 2, 128, 128);
    let (hk, hv, gdn_d, conv_k) = (2usize, 2, 128, 4);
    let (ple_dim, ple_shards) = (128usize, 2);

    let mut st = StBuilder::new();
    let mut oqh_map = serde_json::Map::new();
    let mut q_over = serde_json::Map::new();

    st.push_bf16(
        "language_model.model.embed_tokens.weight",
        vec![vocab, h],
        &rand_vec(&mut rng, vocab * h, 0.05),
    );
    st.push_bf16(
        "language_model.lm_head.weight",
        vec![vocab, h],
        &rand_vec(&mut rng, vocab * h, 0.05),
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

    let moe_codes = [
        TrellisCode::T3p5,
        TrellisCode::T3,
        TrellisCode::T3p5,
        TrellisCode::T4,
    ];
    for (idx, &moe_code) in moe_codes.iter().enumerate() {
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
            // Layer 1 PLE: 4-bit affine gs=32 sharded table (supports BOTH Ram and Mmap!)
            // plus key_proj & value_proj with DIFFERENT tq_isign (tests blake3 non-fusion guard!).
            let per_shard_rows = 256usize;
            let per_head_dim = ple_dim / 4; // (ngram_size - 1) * heads_per_ngram = 4 heads
            for sh in 0..ple_shards {
                let raw = backend.tensor_from_f32(
                    &rand_vec(&mut rng, per_shard_rows * per_head_dim, 0.05),
                    &TensorShape::new(vec![per_shard_rows, per_head_dim]),
                )?;
                let raw_bf = backend.cast_bf16(&raw)?;
                let qa = backend.quantize_affine(&raw_bf, 32, 4)?;
                let sp = format!("{lp}.ple.ple_embedding.ngram_embedding.shards.{sh}");
                let w_u32: Vec<u32> = backend
                    .reshape(
                        &qa.weight,
                        &[i32::try_from(per_shard_rows * per_head_dim / 8)?],
                    )?
                    .to_vec_i64()?
                    .into_iter()
                    .map(|v| v as u32)
                    .collect();
                st.push_u32(format!("{sp}.weight"), qa.weight.shape(), &w_u32);
                st.push_bf16(
                    format!("{sp}.scales"),
                    qa.scales.shape(),
                    &qa.scales.to_vec_f32()?,
                );
                st.push_bf16(
                    format!("{sp}.biases"),
                    qa.biases.shape(),
                    &qa.biases.to_vec_f32()?,
                );
                q_over.insert(sp, json!({ "bits": 4, "group_size": 32, "mode": "affine" }));
            }
            // Key/value proj with distinct tq_isign (rot_in=128, rot_out=128).
            let is_k: Vec<u32> = (0..ple_dim / 32).map(|_| rng.next_u32()).collect();
            let is_v: Vec<u32> = is_k.iter().map(|&w| w ^ 0xFFFF_FFFF).collect();
            st.push_oqh_dense(
                &mut rng,
                &format!("{lp}.ple.key_proj"),
                TrellisCode::T6,
                hc * h,
                ple_dim,
                128,
                Some(&is_k),
                &mut oqh_map,
            )?;
            st.push_oqh_dense(
                &mut rng,
                &format!("{lp}.ple.value_proj"),
                TrellisCode::T6,
                h,
                ple_dim,
                128,
                Some(&is_v),
                &mut oqh_map,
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

        if idx != 2 {
            let gdn_is: Vec<u32> = (0..h / 32).map(|_| rng.next_u32()).collect();
            let conv_dim = (2 * hk + hv) * gdn_d; // 512
            let z_dim = hv * gdn_d; // 256
            st.push_oqh_dense(
                &mut rng,
                &format!("{lp}.linear_attn.in_proj_qkv"),
                TrellisCode::T6,
                conv_dim,
                h,
                256,
                Some(&gdn_is),
                &mut oqh_map,
            )?;
            st.push_oqh_dense(
                &mut rng,
                &format!("{lp}.linear_attn.in_proj_z"),
                TrellisCode::T6,
                z_dim,
                h,
                256,
                Some(&gdn_is),
                &mut oqh_map,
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
            st.push_oqh_dense(
                &mut rng,
                &format!("{lp}.linear_attn.out_proj"),
                TrellisCode::T6,
                h,
                z_dim,
                256,
                None,
                &mut oqh_map,
            )?;
        }

        // MoE: dense router + pre-fused trellis switch_mlp + trellis shared_expert + dense shared_gate.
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
        st.push_oqh_dense(
            &mut rng,
            &format!("{lp}.mlp.shared_expert.gate_up_proj"),
            TrellisCode::T6,
            2 * ns,
            h,
            256,
            None,
            &mut oqh_map,
        )?;
        st.push_oqh_dense(
            &mut rng,
            &format!("{lp}.mlp.shared_expert.down_proj"),
            TrellisCode::T6,
            h,
            ns,
            128,
            None,
            &mut oqh_map,
        )?;
        st.push_oqh_switch(
            &mut rng,
            &format!("{lp}.mlp.switch_mlp.gate_up_proj"),
            moe_code,
            ne,
            2 * ni,
            h,
            256,
            true,
            &mut oqh_map,
        )?;
        st.push_oqh_switch(
            &mut rng,
            &format!("{lp}.mlp.switch_mlp.down_proj"),
            moe_code,
            ne,
            h,
            ni,
            128,
            false,
            &mut oqh_map,
        )?;
    }

    // Overwrite Layer 2 Full Attention with exact Qwen4 shapes: n_kv=2, hd=64 -> k=128, v=128,
    // n_heads=8 -> q=1024 (with gate), index_qk = (4+1)*64 = 320? Wait: rot_out=128 requires
    // index_qk out_features % 128 == 0! With idx_h=3, idx_d=64 -> (3+1)*64 = 256 (multiple of 128!).
    let lp2 = "language_model.model.layers.2";
    let (fn_heads, fn_kv, fhd, fidx_h, fidx_d) = (4usize, 1, 128, 3, 128);
    let shared_attn_is: Vec<u32> = (0..h / 32).map(|_| rng.next_u32()).collect();
    st.push_oqh_dense(
        &mut rng,
        &format!("{lp2}.self_attn.q_proj"),
        TrellisCode::T6,
        fn_heads * fhd * 2,
        h,
        256,
        Some(&shared_attn_is),
        &mut oqh_map,
    )?;
    st.push_oqh_dense(
        &mut rng,
        &format!("{lp2}.self_attn.k_proj"),
        TrellisCode::T6,
        fn_kv * fhd,
        h,
        256,
        Some(&shared_attn_is),
        &mut oqh_map,
    )?;
    st.push_oqh_dense(
        &mut rng,
        &format!("{lp2}.self_attn.v_proj"),
        TrellisCode::T6,
        fn_kv * fhd,
        h,
        256,
        Some(&shared_attn_is),
        &mut oqh_map,
    )?;
    st.push_oqh_dense(
        &mut rng,
        &format!("{lp2}.self_attn.indexer.index_qk_proj"),
        TrellisCode::T6,
        (fidx_h + 1) * fidx_d,
        h,
        256,
        Some(&shared_attn_is),
        &mut oqh_map,
    )?;
    st.push_oqh_dense(
        &mut rng,
        &format!("{lp2}.self_attn.o_proj"),
        TrellisCode::T6,
        h,
        fn_heads * fhd,
        256,
        None,
        &mut oqh_map,
    )?;
    st.push_bf16(
        format!("{lp2}.self_attn.q_norm.weight"),
        vec![fhd],
        &vec![0.0; fhd],
    );
    st.push_bf16(
        format!("{lp2}.self_attn.k_norm.weight"),
        vec![fhd],
        &vec![0.0; fhd],
    );
    st.push_bf16(
        format!("{lp2}.self_attn.indexer.q_layernorm.weight"),
        vec![fidx_d],
        &vec![0.0; fidx_d],
    );
    st.push_bf16(
        format!("{lp2}.self_attn.indexer.k_layernorm.weight"),
        vec![fidx_d],
        &vec![0.0; fidx_d],
    );

    let cfg = json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": h,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "full_attention", "linear_attention"],
            "num_attention_heads": fn_heads,
            "num_key_value_heads": fn_kv,
            "head_dim": fhd,
            "rope_parameters": {
                "partial_rotary_factor": 0.5,
                "rope_theta": 1_000_000.0
            },
            "num_experts": ne,
            "num_experts_per_tok": top_k,
            "norm_topk_prob": true,
            "hc_count": hc,
            "indexer_budget": 128,
            "indexer_n_heads": fidx_h,
            "indexer_head_dim": fidx_d,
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
        },
        "quantization": Value::Object(q_over),
        "omlx_oqh": {
            "version": 2,
            "tensors": Value::Object(oqh_map)
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    st.write_to(&dir.join("model.safetensors"))?;
    Ok(())
}

#[test]
fn oqh_v2_qwen4_e2e_warmup_ple_mmap_and_l8_verify_parity() -> Result<(), Box<dyn std::error::Error>>
{
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let dir = std::env::temp_dir().join(format!("oxil_oqh_v2_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    build_mini_oqh_v2_qwen4(&backend, &dir)?;

    let model_ram = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 0,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;
    let model_mmap = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Mmap,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    // 1. Warmup representative layers MUST cover Layer 3 (t4 experts!) in addition to {0, 1, 2}.
    let rep = model_ram.representative_layer_indices();
    assert_eq!(
        rep,
        vec![0, 1, 2, 3],
        "warmup must include deeper t4 layer 3"
    );
    let _ = model_ram.warmup_serving_shaders(&backend, KvQuantMode::Bf16, None, None)?;

    // 2. Prefill (L=12) exercises op_trellis_gemm + op_trellis_moe_prefill; verify PLE mmap == ram!
    let prompt: Vec<TokenId> = (1u32..=12).map(TokenId).collect();
    let mut cache_ram = model_ram.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let mut cache_mmap = model_mmap.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let pre_ram = model_ram
        .forward(&backend, &prompt, &mut cache_ram)?
        .to_vec_f32()?;
    let pre_mmap = model_mmap
        .forward(&backend, &prompt, &mut cache_mmap)?
        .to_vec_f32()?;
    assert_eq!(pre_ram.len(), pre_mmap.len());
    for (i, (&a, &b)) in pre_ram.iter().zip(pre_mmap.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "PLE mmap vs ram bit mismatch at logit {i}"
        );
    }

    // 3. Layer-by-layer Direct Metal vs libmlx oracle check on L=1!
    let verify_toks: Vec<TokenId> = (20u32..28).map(TokenId).collect();
    {
        let mut c_ref = model_ram.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
        let mut c_dir = model_ram.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
        let _ = model_ram.forward(&backend, &prompt, &mut c_ref)?;
        let _ = model_ram.forward(&backend, &prompt, &mut c_dir)?;
        let (rl, rtr) =
            model_ram.forward_decode_reference_one(&backend, verify_toks[0], &mut c_ref, true)?;
        let (dl, dtr) =
            model_ram.forward_decode_one_audited(&backend, verify_toks[0], &mut c_dir, true)?;
        let om = crate::qwen4::compute_logit_oracle_metrics(&backend, &dl, &rl)?;
        let tr = crate::qwen4::compare_layer_traces(&dtr, &rtr)?;
        eprintln!(
            "  oQh L=1 oracle: kl={:.2e} top1={}/{} l0={:.2e} l1={:.2e} l2={:.2e} l3={:.2e}",
            om.kl_fwd,
            om.cand_top1,
            om.ref_top1,
            tr[0].rel_l2,
            tr[1].rel_l2,
            tr[2].rel_l2,
            tr[3].rel_l2
        );
    }

    // 3b. Speculative L=8 verify vs 8 sequential L=1 decodes on BF16 KV!
    let mut cache_l1 = model_ram.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let _ = model_ram.forward(&backend, &prompt, &mut cache_l1)?;
    let mut l1_logits = Vec::new();
    for &tok in &verify_toks {
        l1_logits.push(
            model_ram
                .forward(&backend, &[tok], &mut cache_l1)?
                .to_vec_f32()?,
        );
    }

    let (l8_tensor, _, _vstate, _) = model_ram.forward_verify_batch_tapped(
        &backend,
        &verify_toks,
        &mut cache_ram,
        &[],
        DFlashTapMode::PostNextHcMix,
    )?;
    assert_eq!(
        model_ram.direct_metal_decline_reason(),
        None,
        "oQh v2 Qwen4 must execute natively in Direct Metal (zero libmlx fallback)"
    );
    let l8_flat = l8_tensor.to_vec_f32()?;
    let vocab = pre_ram.len();
    for step in 0..verify_toks.len() {
        let got = &l8_flat[step * vocab..(step + 1) * vocab];
        let exp = &l1_logits[step];
        let argmax_got = got
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        let argmax_exp = exp
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        let max_diff = got
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_abs = exp.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        eprintln!(
            "  oQh step={step}: max_diff={max_diff:.6} max_abs={max_abs:.4} top1={argmax_got}/{argmax_exp} gap={:.6}",
            (exp[argmax_exp] - exp[argmax_got]).abs()
        );
        if argmax_got != argmax_exp {
            assert!(
                (exp[argmax_exp] - exp[argmax_got]).abs() <= max_diff * 2.0,
                "L=8 vs L=1 argmax diverged beyond ULP margin at step {step}: {argmax_got} vs {argmax_exp}"
            );
        }
        assert!(
            max_diff <= 2.5e-2,
            "L=8 vs L=1 max_abs_diff={max_diff} at step {step}"
        );
    }

    // 4. Direct Metal FITQ L=8 vs unfused libmlx FITQ reference oracle!
    let mut cache_ref = model_ram.new_cache_reserved(&backend, KvQuantMode::Bf16, 64)?;
    let _ = model_ram.forward(&backend, &prompt, &mut cache_ref)?;
    let vocab_i32 = i32::try_from(vocab)?;
    for (step, &tok) in verify_toks.iter().enumerate() {
        let (ref_l, _) =
            model_ram.forward_decode_reference_one(&backend, tok, &mut cache_ref, false)?;
        let st_i32 = i32::try_from(step)?;
        let dir_l = backend.slice(&l8_tensor, &[0, st_i32, 0], &[1, st_i32 + 1, vocab_i32])?;
        let metrics = crate::qwen4::compute_logit_oracle_metrics(&backend, &dir_l, &ref_l)?;
        assert!(
            metrics.kl_fwd < 1e-4 && metrics.top1_match,
            "oQh v2 Direct Metal vs libmlx oracle diverged at step {step}: {metrics:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
