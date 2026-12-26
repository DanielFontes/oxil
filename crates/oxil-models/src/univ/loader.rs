//! Zero-copy Safetensors shard mapper building `UnivInitDesc` for `DirectUnivEngine`.

use std::path::Path;

use crate::ModelError;
use crate::safetensors_catalog::{SafetensorsCatalog, ShardLayout, filter_shards};
use crate::univ::spec::{UnivDFlashConfig, UniversalConfig};
use oxil_metal::univ::{
    UnivBufDesc, UnivDFlashDesc, UnivDFlashLayerDesc, UnivInitDesc, UnivLayerDesc, UnivLinearDesc,
};

const LAYOUT: ShardLayout = ShardLayout {
    index_names: &["model.safetensors.index.json"],
    prefer_single: true,
};

#[derive(Clone, Copy)]
struct TensorLoc<'a> {
    shard_idx: u32,
    abs_offset: u64,
    dtype: &'a str,
    shape: &'a [usize],
}

/// Tensors of one checkpoint directory, numbered into the engine-wide shard list, plus the
/// directory's default quantization.
struct TensorDir {
    catalog: SafetensorsCatalog,
    base: u32,
    bits: u32,
    gs: u32,
}

impl TensorDir {
    fn open(paths: &mut Vec<String>, dir: &Path, bits: u32, gs: u32) -> Result<Self, ModelError> {
        let catalog = SafetensorsCatalog::open(dir, LAYOUT)?;
        let base = u32::try_from(paths.len())
            .map_err(|_| ModelError::InvalidShape("too many safetensors shards".into()))?;
        paths.extend(catalog.shard_paths.iter().map(|p| p.display().to_string()));
        Ok(Self {
            catalog,
            base,
            bits,
            gs,
        })
    }

    #[allow(clippy::cast_possible_truncation)]
    fn loc(&self, name: &str) -> Option<TensorLoc<'_>> {
        self.catalog.get(name).map(|(idx, meta)| TensorLoc {
            shard_idx: self.base + idx as u32,
            abs_offset: meta.file_start as u64,
            dtype: &meta.dtype_name,
            shape: &meta.shape,
        })
    }

    fn contains(&self, name: &str) -> bool {
        self.catalog.get(name).is_some()
    }

    fn linear(&self, stem: &str, rows: usize, cols: usize) -> Result<UnivLinearDesc, ModelError> {
        resolve_linear(self, stem, rows, cols)
            .ok_or_else(|| ModelError::MissingWeight(format!("{stem}.weight")))
    }

    fn opt_linear(&self, stem: &str, rows: usize, cols: usize) -> UnivLinearDesc {
        resolve_linear(self, stem, rows, cols).unwrap_or_default()
    }

    fn opt_buf(&self, key: &str) -> UnivBufDesc {
        self.loc(key)
            .map_or_else(UnivBufDesc::default, |loc| UnivBufDesc {
                shard: loc.shard_idx,
                off: loc.abs_offset,
                is_f16: loc.dtype == "F16",
                present: true,
            })
    }

    fn buf(&self, key: &str) -> Result<UnivBufDesc, ModelError> {
        Some(self.opt_buf(key))
            .filter(|b| b.present)
            .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))
    }
}

#[allow(clippy::cast_possible_truncation)]
fn resolve_linear(
    dir: &TensorDir,
    stem: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Option<UnivLinearDesc> {
    let (default_bits, default_gs) = (dir.bits, dir.gs);
    let w = dir.loc(&format!("{stem}.weight"))?;
    let rows = w.shape.first().copied().unwrap_or(expected_rows);
    let w_cols = w.shape.get(1).copied().unwrap_or(expected_cols);
    if let (Some(s), Some(b)) = (
        dir.loc(&format!("{stem}.scales")),
        dir.loc(&format!("{stem}.biases")),
    ) {
        let s_cols = s.shape.get(1).copied().unwrap_or(1).max(1);
        let cols = if expected_cols > 0 {
            expected_cols
        } else {
            s_cols * (default_gs as usize).max(1)
        };
        let gs = (cols / s_cols).max(1) as u32;
        let bits = if cols > 0 && w.dtype == "U32" {
            ((w_cols * 32) / cols) as u32
        } else {
            default_bits.max(4)
        };
        Some(UnivLinearDesc {
            w_shard: w.shard_idx,
            w_off: w.abs_offset,
            s_shard: s.shard_idx,
            s_off: s.abs_offset,
            b_shard: b.shard_idx,
            b_off: b.abs_offset,
            rows: rows as u32,
            cols: cols as u32,
            bits,
            gs,
            is_f16: s.dtype == "F16",
            present: true,
        })
    } else {
        Some(UnivLinearDesc {
            w_shard: w.shard_idx,
            w_off: w.abs_offset,
            s_shard: 0,
            s_off: 0,
            b_shard: 0,
            b_off: 0,
            rows: rows as u32,
            cols: w_cols as u32,
            bits: 0,
            gs: 0,
            is_f16: w.dtype == "F16",
            present: true,
        })
    }
}

/// Builds the complete zero-copy `UnivInitDesc` for `DirectUnivEngine::create`.
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
pub fn build_univ_init_desc(
    model_dir: &Path,
    cfg: &UniversalConfig,
    dflash_dir: Option<&Path>,
    kv_mode: u32,
) -> Result<UnivInitDesc, ModelError> {
    let mut shard_paths = Vec::new();
    let base = TensorDir::open(
        &mut shard_paths,
        model_dir,
        cfg.quant_bits,
        cfg.quant_group_size,
    )?;

    let prefix = if base.contains("language_model.model.embed_tokens.weight") {
        "language_model.model"
    } else if base.contains("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else if base.contains("model.embed_tokens.weight") {
        "model"
    } else {
        return Err(ModelError::MissingWeight(
            "embed_tokens.weight (tried language_model.model.*, model.language_model.* and model.*)".into(),
        ));
    };

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;
    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;

    let embed_tokens = base.linear(&format!("{prefix}.embed_tokens"), v, h)?;
    let final_norm = base.buf(&format!("{prefix}.norm.weight"))?;
    let lm_head = resolve_linear(&base, "language_model.lm_head", v, h)
        .or_else(|| resolve_linear(&base, "lm_head", v, h))
        .unwrap_or(embed_tokens);

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for (i, sched) in cfg.layer_schedule.iter().enumerate() {
        let lp = format!("{prefix}.layers.{i}");
        let input_norm = base.buf(&format!("{lp}.input_layernorm.weight"))?;
        let raw_post_attn = base.opt_buf(&format!("{lp}.post_attention_layernorm.weight"));
        let raw_pre_ffn = base.opt_buf(&format!("{lp}.pre_feedforward_layernorm.weight"));
        let raw_post_ffn = base.opt_buf(&format!("{lp}.post_feedforward_layernorm.weight"));

        // Sandwich-norm models (Muse Glimmer, Gemma2/3) have all 4 norms; standard pre-norm
        // models (Llama, Qwen2/3, Mistral) use `post_attention_layernorm` as the pre-MLP norm.
        let (post_attn_norm, pre_ffn_norm, post_ffn_norm) = if raw_pre_ffn.present {
            (raw_post_attn, raw_pre_ffn, raw_post_ffn)
        } else {
            (
                UnivBufDesc::default(),
                raw_post_attn,
                UnivBufDesc::default(),
            )
        };
        if !pre_ffn_norm.present {
            return Err(ModelError::MissingWeight(format!(
                "{lp}.pre_feedforward_layernorm.weight or post_attention_layernorm.weight"
            )));
        }

        let attn = |name: &str| format!("{lp}.self_attn.{name}");
        let mlp = |name: &str| format!("{lp}.mlp.{name}");
        layers.push(UnivLayerDesc {
            input_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
            q_proj: base.linear(&attn("q_proj"), q_dim, h)?,
            k_proj: base.linear(&attn("k_proj"), kv_dim, h)?,
            v_proj: base.linear(&attn("v_proj"), kv_dim, h)?,
            o_proj: base.linear(&attn("o_proj"), h, q_dim)?,
            attn_gate_proj: base.opt_linear(&attn("gate_proj"), q_dim, h),
            q_norm: base.opt_buf(&attn("q_norm.weight")),
            k_norm: base.opt_buf(&attn("k_norm.weight")),
            gate_proj: base.linear(&mlp("gate_proj"), inter, h)?,
            up_proj: base.linear(&mlp("up_proj"), inter, h)?,
            down_proj: base.linear(&mlp("down_proj"), h, inter)?,
            rope_theta: sched.rope_theta,
            sliding_window: sched.sliding_window,
            is_sliding: sched.is_sliding,
            has_rope: sched.has_rope,
        });
    }

    let dflash = if let Some(df_dir) = dflash_dir {
        build_dflash_desc(&mut shard_paths, df_dir, cfg)?
    } else {
        UnivDFlashDesc::default()
    };

    let mut desc = UnivInitDesc {
        shard_paths,
        hidden_size: h as u32,
        intermediate_size: inter as u32,
        vocab_size: v as u32,
        num_layers: cfg.num_layers as u32,
        num_heads: cfg.num_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        post_norm_eps: cfg.post_norm_eps,
        attn_scale: cfg.attn_scale,
        qk_scale_factor: cfg.qk_scale_factor,
        embed_scale: cfg.embed_scale,
        output_multiplier: cfg.output_multiplier,
        final_logit_softcap: cfg.final_logit_softcap,
        norm_embed_weightless: cfg.norm_embed_weightless,
        layer_norms_zero_centered: cfg.layer_norms_zero_centered,
        final_norm_zero_centered: cfg.final_norm_zero_centered,
        qk_norm_mode: cfg.qk_norm_mode,
        use_gelu_tanh: cfg.use_gelu_tanh,
        kv_mode,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        dflash,
    };
    compact_referenced_shards(&mut desc);
    Ok(desc)
}

/// Visits every active shard index inside `desc` (shared by shard-mark and shard-remap passes).
fn for_each_shard_mut(desc: &mut UnivInitDesc, mut f: impl FnMut(&mut u32)) {
    fn visit_buf(b: &mut UnivBufDesc, f: &mut impl FnMut(&mut u32)) {
        if b.present {
            f(&mut b.shard);
        }
    }
    fn visit_lin(l: &mut UnivLinearDesc, f: &mut impl FnMut(&mut u32)) {
        if l.present {
            f(&mut l.w_shard);
            if l.bits > 0 {
                f(&mut l.s_shard);
                f(&mut l.b_shard);
            }
        }
    }
    visit_lin(&mut desc.embed_tokens, &mut f);
    visit_buf(&mut desc.final_norm, &mut f);
    visit_lin(&mut desc.lm_head, &mut f);
    for l in &mut desc.layers {
        for b in [
            &mut l.input_norm,
            &mut l.post_attn_norm,
            &mut l.pre_ffn_norm,
            &mut l.post_ffn_norm,
            &mut l.q_norm,
            &mut l.k_norm,
        ] {
            visit_buf(b, &mut f);
        }
        for lin in [
            &mut l.q_proj,
            &mut l.k_proj,
            &mut l.v_proj,
            &mut l.o_proj,
            &mut l.attn_gate_proj,
            &mut l.gate_proj,
            &mut l.up_proj,
            &mut l.down_proj,
        ] {
            visit_lin(lin, &mut f);
        }
    }
    if desc.dflash.enabled {
        let df = &mut desc.dflash;
        visit_lin(&mut df.fc, &mut f);
        visit_buf(&mut df.hidden_norm, &mut f);
        visit_buf(&mut df.final_norm, &mut f);
        visit_lin(&mut df.selector_hidden_proj, &mut f);
        visit_buf(&mut df.selector_pred_cb, &mut f);
        visit_buf(&mut df.selector_succ_cb, &mut f);
        for l in &mut df.layers {
            for b in [
                &mut l.input_norm,
                &mut l.post_attn_norm,
                &mut l.q_norm,
                &mut l.k_norm,
                &mut l.attn_conv_base,
                &mut l.mlp_conv_base,
            ] {
                visit_buf(b, &mut f);
            }
            for lin in [
                &mut l.q_proj,
                &mut l.k_proj,
                &mut l.v_proj,
                &mut l.o_proj,
                &mut l.gate_proj,
                &mut l.up_proj,
                &mut l.down_proj,
                &mut l.attn_conv_proj,
                &mut l.mlp_conv_proj,
            ] {
                visit_lin(lin, &mut f);
            }
        }
    }
}

/// Prunes unreferenced safetensors shards (e.g. 3.5 GB vision-only shards on VLM checkpoints)
/// so Metal never opens, mmaps, or pins unused files, and remaps all shard indices densely.
fn compact_referenced_shards(desc: &mut UnivInitDesc) {
    let mut used = vec![false; desc.shard_paths.len()];
    for_each_shard_mut(desc, |s| {
        if let Some(slot) = used.get_mut(*s as usize) {
            *slot = true;
        }
    });
    if used.iter().all(|&x| x) {
        return;
    }
    let remap = filter_shards(&mut desc.shard_paths, |i| used[i]);
    for_each_shard_mut(desc, |s| *s = remap[*s as usize]);
}

#[allow(clippy::cast_possible_truncation)]
fn build_dflash_desc(
    shard_paths: &mut Vec<String>,
    df_dir: &Path,
    target: &UniversalConfig,
) -> Result<UnivDFlashDesc, ModelError> {
    let df_cfg = UnivDFlashConfig::from_dir(df_dir, target)?;
    let map = TensorDir::open(
        shard_paths,
        df_dir,
        df_cfg.quant_bits,
        df_cfg.quant_group_size,
    )?;
    let pfx = if map.contains("model.fc.weight") {
        "model."
    } else {
        ""
    };
    let h = df_cfg.hidden_size;
    let inter = df_cfg.intermediate_size;
    let q_dim = df_cfg.num_heads * df_cfg.head_dim;
    let kv_dim = df_cfg.num_kv_heads * df_cfg.head_dim;
    let fc_in = df_cfg.target_layer_ids.len() * h;
    let conv_out = 2 * df_cfg.conv_taps * (h / df_cfg.conv_group_size.max(1));

    let fc = map.linear(&format!("{pfx}fc"), h, fc_in)?;
    let hidden_norm = map.buf(&format!("{pfx}hidden_norm.weight"))?;
    let final_norm = map.buf(&format!("{pfx}norm.weight"))?;
    let sel_rank = df_cfg.selector_rank;
    let selector = |name: &str| format!("{pfx}candidate_selector.{name}");
    let selector_hidden_proj = map.opt_linear(&selector("hidden_projection"), sel_rank, h);
    let selector_pred_cb = map.opt_buf(&selector("predecessor_codebook"));
    let selector_succ_cb = map.opt_buf(&selector("successor_codebook"));
    let effective_sel_rank = if selector_hidden_proj.present {
        selector_hidden_proj.rows
    } else {
        sel_rank as u32
    };

    let mut layers = Vec::with_capacity(df_cfg.num_layers);
    for i in 0..df_cfg.num_layers {
        let lp = format!("{pfx}layers.{i}");
        let attn = |name: &str| format!("{lp}.self_attn.{name}");
        let mlp = |name: &str| format!("{lp}.mlp.{name}");
        layers.push(UnivDFlashLayerDesc {
            input_norm: map.buf(&format!("{lp}.input_layernorm.weight"))?,
            post_attn_norm: map.buf(&format!("{lp}.post_attention_layernorm.weight"))?,
            q_proj: map.linear(&attn("q_proj"), q_dim, h)?,
            k_proj: map.linear(&attn("k_proj"), kv_dim, h)?,
            v_proj: map.linear(&attn("v_proj"), kv_dim, h)?,
            o_proj: map.linear(&attn("o_proj"), h, q_dim)?,
            q_norm: map.buf(&attn("q_norm.weight"))?,
            k_norm: map.buf(&attn("k_norm.weight"))?,
            gate_proj: map.linear(&mlp("gate_proj"), inter, h)?,
            up_proj: map.linear(&mlp("up_proj"), inter, h)?,
            down_proj: map.linear(&mlp("down_proj"), h, inter)?,
            attn_conv_base: map.opt_buf(&format!("{lp}.attention_conv.base_kernel")),
            attn_conv_proj: map.opt_linear(
                &format!("{lp}.attention_conv.kernel_projection"),
                conv_out,
                h,
            ),
            mlp_conv_base: map.opt_buf(&format!("{lp}.mlp_conv.base_kernel")),
            mlp_conv_proj: map.opt_linear(&format!("{lp}.mlp_conv.kernel_projection"), conv_out, h),
        });
    }

    Ok(UnivDFlashDesc {
        enabled: true,
        num_layers: df_cfg.num_layers as u32,
        n_q: df_cfg.num_heads as u32,
        n_kv: df_cfg.num_kv_heads as u32,
        head_dim: df_cfg.head_dim as u32,
        hidden_size: h as u32,
        inter_size: inter as u32,
        block_size: df_cfg.block_size as u32,
        mask_token_id: df_cfg.mask_token_id,
        max_ctx: df_cfg.max_ctx as u32,
        conv_taps: df_cfg.conv_taps as u32,
        conv_group_size: df_cfg.conv_group_size as u32,
        rope_theta: df_cfg.rope_theta,
        rms_eps: df_cfg.rms_norm_eps,
        target_layer_ids: df_cfg.target_layer_ids,
        fc,
        hidden_norm,
        final_norm,
        selector_rank: effective_sel_rank,
        selector_top_k: df_cfg.selector_top_k as u32,
        selector_hidden_proj,
        selector_pred_cb,
        selector_succ_cb,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "experimental M1 ANE comparison, requires exclusive GPU memory"]
    fn glimmer_compare_ane() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::path::PathBuf::from(std::env::var("GLIMMER_MODEL")?);
        let draft = std::path::PathBuf::from(std::env::var("GLIMMER_DRAFT")?);
        let cfg = UniversalConfig::from_dir(&dir)?;
        let desc = build_univ_init_desc(&dir, &cfg, Some(&draft), 2)?;
        let mut engine = oxil_metal::univ::DirectUnivEngine::create(&desc)?;
        let tokenizer = crate::Qwen4Tokenizer::load(&dir)?;
        let encode = |text| {
            tokenizer
                .encode_segment(text, false)
                .iter()
                .take(512)
                .map(|id| id.0)
                .collect::<Vec<_>>()
        };
        let mut passed = true;
        for (case, tokens) in [
            ("code", encode(include_str!("hot_pool.rs"))),
            (
                "prose",
                encode(include_str!("../../../../docs/ARCHITECTURE.md")),
            ),
            ("synthetic", (0..512).map(|i| 100 + i * 31 % 997).collect()),
        ] {
            eprintln!("ANE case: {case}");
            passed &= engine.compare_ane_prefill(&tokens)?;
            assert_eq!(engine.kv_pos()?, 0);
        }
        assert!(passed, "ANE prefill rejected: KL or greedy drift");
        Ok(())
    }

    #[test]
    #[ignore = "requires local Glimmer weights and exclusive GPU memory"]
    fn glimmer_prefill_vector_parity() -> Result<(), Box<dyn std::error::Error>> {
        check_prefill("glimmer_prefill_vector_parity", false)
    }

    #[test]
    #[ignore = "requires M1, SpeedD3, Q4 DFlash2 and exclusive GPU memory"]
    fn glimmer_splash_profile_parity() -> Result<(), Box<dyn std::error::Error>> {
        check_prefill("glimmer_splash_profile_parity", true)
    }

    fn check_prefill(filter: &str, splash: bool) -> Result<(), Box<dyn std::error::Error>> {
        // The Metal dispatch switches are latched at process startup. Run each
        // variant in isolation so only one copy of the model is ever resident.
        if std::env::var_os("GLIMMER_PREFILL_CHILD").is_none() {
            let mut reference = None;
            let mut selected = String::new();
            let cache = std::env::temp_dir().join(format!("oxil-splash-{}", std::process::id()));
            if splash {
                std::fs::create_dir(&cache)?;
            }
            for enabled in ["0", "1"].into_iter().chain(splash.then_some("cached")) {
                let result = std::process::Command::new(std::env::current_exe()?)
                    .args([filter, "--ignored", "--nocapture"])
                    .env("GLIMMER_PREFILL_CHILD", enabled)
                    .env("GLIMMER_TEST_CACHE", &cache)
                    .env("OXIL_UNIV_GLIMMER_OPTS", "1")
                    .env("OXIL_UNIV_PREFILL_VEC", if splash { "1" } else { enabled })
                    .output()?;
                let log = String::from_utf8_lossy(&result.stderr);
                eprint!("{log}");
                assert!(result.status.success());
                if splash && enabled == "1" {
                    assert!(log.contains("Splash: 4096/19968 GPU"));
                    assert!(log.contains("Splash: 6144/19968 GPU"));
                    assert_eq!(log.matches("worst RMS").count(), 2);
                    selected = log
                        .lines()
                        .find_map(|s| s.strip_prefix("Splash: selected "))
                        .ok_or("missing calibration result")?
                        .to_owned();
                    if !selected.starts_with("0/") {
                        // Approximate prefill: compare the cached run to the
                        // selected split, and report GPU drift separately.
                        reference = None;
                    }
                } else if enabled == "cached" {
                    assert!(log.contains(&format!("Splash: cached {selected}")));
                    assert!(!log.contains("hybrid"));
                } else {
                    assert!(!log.contains("Splash:"));
                }
                let text = String::from_utf8(result.stdout)?;
                assert!(!log.contains("reverting to GPU") && !log.contains("retiring split"));
                let digest = text
                    .lines()
                    .find_map(|s| s.strip_prefix("logits: "))
                    .ok_or("missing logits")?;
                assert_eq!(reference.get_or_insert_with(|| digest.to_owned()), digest);
            }
            if splash {
                std::fs::remove_dir_all(cache)?;
            }
            return Ok(());
        }
        if splash && std::env::var("GLIMMER_PREFILL_CHILD")? != "0" {
            let cache = std::path::PathBuf::from(std::env::var("GLIMMER_TEST_CACHE")?);
            oxil_metal::univ::enable_splash_m1(Some(&cache));
        }
        let dir = std::path::PathBuf::from(std::env::var("GLIMMER_MODEL")?);
        let draft = std::path::PathBuf::from(std::env::var("GLIMMER_DRAFT")?);
        let cfg = UniversalConfig::from_dir(&dir)?;
        let desc = build_univ_init_desc(&dir, &cfg, Some(&draft), 2)?;
        let engine = oxil_metal::univ::DirectUnivEngine::create(&desc)?;
        assert_eq!(engine.kv_pos()?, 0);
        let ids: Vec<_> = (0..1024).map(|i| 100 + i * 31 % 997).collect();
        let mut logits = vec![0.0; cfg.vocab_size];
        let mut hash = blake3::Hasher::new();
        let mut position = 0;
        for n in [128, 512, 1024, 137] {
            let start = std::time::Instant::now();
            let token = engine.prefill_chunk(&ids[..n], true, Some(&mut logits))?;
            position += u32::try_from(n)?;
            assert_eq!(engine.kv_pos()?, position);
            eprintln!(
                "vec={} n={n}: {:?}",
                std::env::var("OXIL_UNIV_PREFILL_VEC")?,
                start.elapsed()
            );
            hash.update(&token.to_le_bytes());
            for x in &logits {
                assert!(x.is_finite());
                hash.update(&x.to_le_bytes());
            }
        }
        if splash {
            splash_diagnostics(&engine, &dir, cfg.vocab_size)?;
        }
        println!("\nlogits: {}", hash.finalize());
        Ok(())
    }

    fn splash_diagnostics(
        engine: &oxil_metal::univ::DirectUnivEngine,
        dir: &Path,
        vocab: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cache = std::path::PathBuf::from(std::env::var("GLIMMER_TEST_CACHE")?);
        let mode = std::env::var("GLIMMER_PREFILL_CHILD")?;
        if mode == "cached" {
            return Ok(());
        }
        let tokenizer = crate::Qwen4Tokenizer::load(dir)?;
        for (case, text) in [
            ("code", include_str!("hot_pool.rs")),
            ("prose", include_str!("../../../../docs/ARCHITECTURE.md")),
        ] {
            let ids: Vec<_> = tokenizer
                .encode_segment(text, false)
                .into_iter()
                .take(1056)
                .map(|id| id.0)
                .collect();
            assert_eq!(ids.len(), 1056);
            engine.reset()?;
            engine.prefill_chunk(&ids[..1024], true, None)?;
            let mut logits = vec![0.0; 32 * vocab];
            for (tokens, rows) in ids[1024..].chunks(8).zip(logits.chunks_mut(8 * vocab)) {
                engine.decode_step(tokens, Some(rows))?;
            }
            assert!(logits.iter().all(|v| v.is_finite()));
            let path = cache.join(case);
            if mode == "0" {
                std::fs::write(
                    path,
                    logits
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
                continue;
            }
            let bytes = std::fs::read(path)?;
            let (words, tail) = bytes.as_chunks::<4>();
            assert_eq!(tail, b"");
            let reference = words
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect::<Vec<_>>();
            assert_eq!(reference.len(), logits.len());
            let best = |row: &[f32]| {
                row.iter()
                    .enumerate()
                    .fold(0, |i, (j, v)| if *v > row[i] { j } else { i })
            };
            let mut matches = 0;
            let mut sum = 0.;
            for (p, q) in reference
                .chunks_exact(vocab)
                .zip(logits.chunks_exact(vocab))
            {
                let (a, b) = (best(p), best(q));
                matches += usize::from(a == b);
                let (mut sp, mut sq, mut delta) = (0., 0., 0.);
                for (&x, &y) in p.iter().zip(q) {
                    let x = f64::from(x) - f64::from(p[a]);
                    let y = f64::from(y) - f64::from(q[b]);
                    sp += x.exp();
                    sq += y.exp();
                    delta += x.exp() * (x - y);
                }
                sum += delta / sp + (sq / sp).ln();
            }
            assert!(sum.is_finite());
            eprintln!("{case}: mean KL={} greedy={matches}/32", sum / 32.);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Glimmer weights and exclusive GPU memory"]
    fn glimmer_prefix_and_branch_parity() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::path::PathBuf::from(std::env::var("GLIMMER_MODEL")?);
        let draft = std::path::PathBuf::from(std::env::var("GLIMMER_DRAFT")?);
        let cfg = UniversalConfig::from_dir(&dir)?;
        let desc = build_univ_init_desc(&dir, &cfg, Some(&draft), 2)?;
        let engine = oxil_metal::univ::DirectUnivEngine::create(&desc)?;
        let prefix: Vec<_> = (0..1024).map(|i| 100 + i % 31).collect();
        // The second branch crosses a 32-key page boundary at depth 3.
        engine.prefill_chunk(&prefix, true, None)?;
        engine.prefill_chunk(&prefix[..29], true, None)?;
        let mut tree = vec![0.0; 8 * cfg.vocab_size];
        let mut chain = tree.clone();
        let ids = [12, 14, 16, 18, 20, 22, 24, 26];
        engine.decode_tree_step(&ids, &[-1, 0, 1, 2, 0, 4, 5, 6], Some(&mut tree))?;
        engine.reset()?;
        engine.prefill_chunk(&prefix, true, None)?;
        engine.prefill_chunk(&prefix[..29], true, None)?;
        engine.decode_step(&[12, 20, 22, 24, 26, 14, 16, 18], Some(&mut chain))?;
        let v = cfg.vocab_size;
        assert!(tree.iter().chain(&chain).all(|x| x.is_finite()));
        for (i, j) in [(0, 0), (4, 1), (5, 2), (6, 3), (7, 4)] {
            assert!(
                tree[i * v..(i + 1) * v] == chain[j * v..(j + 1) * v],
                "branch row {i}"
            );
        }
        Ok(())
    }

    #[test]
    fn loads_local_speedd3_mixed_weights_if_present() -> Result<(), ModelError> {
        let Some(home) = std::env::var_os("HOME") else {
            return Ok(());
        };
        let dir = std::path::PathBuf::from(home)
            .join("models/Muse-Glimmer-1.5-30B-Uncensored-SpeedD3-Balanced-VL-MLX");
        if dir.is_dir() {
            let desc = build_univ_init_desc(&dir, &UniversalConfig::from_dir(&dir)?, None, 1)?;
            assert_eq!(desc.layers.len(), 52);
            assert_eq!((desc.embed_tokens.bits, desc.lm_head.bits), (6, 6));
            assert_ne!(
                (desc.embed_tokens.w_shard, desc.embed_tokens.w_off),
                (desc.lm_head.w_shard, desc.lm_head.w_off)
            );
            assert!(
                desc.layers
                    .iter()
                    .all(|l| l.k_proj.bits == 8 && l.v_proj.bits == 8)
            );
            assert!(desc.layers.iter().any(|l| l.gate_proj.bits == 4));
            assert_eq!(desc.shard_paths.len(), 4);
        }
        Ok(())
    }

    #[test]
    fn builds_univ_init_desc_for_local_glimmer_dflash_and_qwen3_if_present()
    -> Result<(), ModelError> {
        let Ok(home) = std::env::var("HOME") else {
            return Ok(());
        };
        let glimmer =
            std::path::PathBuf::from(&home).join("models/Duckets/Muse-Glimmer-1.5-30B-MLX-4bit");
        let dflash = std::path::PathBuf::from(&home)
            .join("models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit");
        if glimmer.is_dir() && dflash.is_dir() {
            let cfg = UniversalConfig::from_dir(&glimmer)?;
            let desc = build_univ_init_desc(&glimmer, &cfg, Some(&dflash), 1)?;
            assert_eq!(desc.num_layers, 52);
            assert_eq!(desc.hidden_size, 6656);
            assert_eq!(desc.intermediate_size, 19968);
            assert_eq!(desc.num_heads, 32);
            assert_eq!(desc.num_kv_heads, 2);
            assert!(desc.dflash.enabled);
            assert_eq!(desc.dflash.num_layers, 5);
            assert_eq!(desc.dflash.selector_rank, 256);
            assert!(desc.dflash.selector_hidden_proj.present);
            assert!(desc.dflash.selector_pred_cb.present);
            assert!(desc.dflash.selector_succ_cb.present);
            assert!(desc.layers[0].attn_gate_proj.present);
            assert!(desc.layers[0].is_sliding && desc.layers[0].has_rope);
            assert!(!desc.layers[3].is_sliding && !desc.layers[3].has_rope);
            // Vision-only shard 4 (3.5 GB) must be pruned so only 3 text + 1 draft shard remain.
            assert_eq!(desc.shard_paths.len(), 4);
        }
        let qwen3 = std::path::PathBuf::from(&home).join("models/mlx-community/Qwen3-4B-4bit");
        if qwen3.is_dir() {
            let cfg = UniversalConfig::from_dir(&qwen3)?;
            let desc = build_univ_init_desc(&qwen3, &cfg, None, 1)?;
            assert_eq!(desc.num_layers, 36);
            assert_eq!(desc.qk_norm_mode, 2);
            assert!(desc.layers[0].q_norm.present && desc.layers[0].k_norm.present);
        }
        Ok(())
    }
}
