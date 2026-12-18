//! Independent pure-Rust FP32 CPU reference oracle for Mistral 5 (`NemoChonk`).
//!
//! Executes the exact official Mistral 5 mathematical specification (Wide Residual 3-stream,
//! 32x GDP H=3, 8x DSA MQA, 4x Dense `clamped_relu2`, 28x Shortcut Latent MoE with MXFP4/Q3
//! experts, and `lm_head`) directly from the raw safetensors shards on CPU in FP32 with zero
//! shared Metal/C++ code, then compares directly against OXIL Direct Metal 4 (`KL` + Top-1 +
//! hidden-state cosine similarity).

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use oxil_models::mistral5::{Mistral5Config, Mistral5FfnKind, Mistral5MixerKind, Mistral5ShardSet};
use oxil_models::{Mistral5KvMode, Mistral5LoadOptions, Mistral5Model};
use serde::Serialize;

use crate::mistral5_oracle_math::{
    bf16_to_f32, clamped_relu2, conv1d_silu, expert_matvec_mxfp4, expert_matvec_q3, linear_rows,
    load_vec_f32, rmsnorm_rows, sigmoid, silu, wide_read, wide_write,
};

#[allow(clippy::many_single_char_names, clippy::cast_precision_loss)]
fn run_cpu_fp32_forward(
    cfg: &Mistral5Config,
    shards: &Mistral5ShardSet,
    tokens: &[u32],
) -> Result<(Vec<f32>, Vec<f32>), Box<dyn Error>> {
    let t_len = tokens.len();
    let d = cfg.dim;
    let nr = cfg.num_residuals;
    let emb_name = if shards.get("tok_embeddings.weight").is_some() {
        "tok_embeddings.weight"
    } else {
        "mm_embeddings.tok_embeddings.weight"
    };
    let emb_raw = shards.tensor_bytes(emb_name)?;
    let mut streams = vec![0.0f32; t_len * nr * d];
    for (t, &tok) in tokens.iter().enumerate() {
        let base = (tok as usize) * d * 2;
        for c in 0..d {
            let v = bf16_to_f32(emb_raw[base + c * 2], emb_raw[base + c * 2 + 1]);
            for s in 0..nr {
                streams[(t * nr + s) * d + c] = v;
            }
        }
    }

    for b in &cfg.blocks {
        let mp = format!("layers.{}", b.mixer_sublayer);
        let arl = load_vec_f32(
            shards,
            &format!("{mp}.attention_connection.reader.read_logit"),
        )?;
        let anw = load_vec_f32(shards, &format!("{mp}.attention_norm.weight"))?;
        let x_m = rmsnorm_rows(
            &wide_read(&streams, &arl, t_len, nr, d),
            &anw,
            t_len,
            d,
            cfg.norm_eps,
        );

        let shortcut_in = if b.ffn == Mistral5FfnKind::ShortcutMoE {
            let srl = load_vec_f32(shards, &format!("{mp}.shortcut_moe_reader.read_logit"))?;
            let snw = load_vec_f32(shards, &format!("{mp}.shortcut_moe_pre_norm.weight"))?;
            Some(rmsnorm_rows(
                &wide_read(&streams, &srl, t_len, nr, d),
                &snw,
                t_len,
                d,
                cfg.norm_eps,
            ))
        } else {
            None
        };

        let m_out = match b.mixer {
            Mistral5MixerKind::Gdp => {
                let h = cfg.gdp_n_qk_heads;
                let hh = cfg.gdp_num_householder;
                let q_raw = linear_rows(shards, &format!("{mp}.attention.wq"), &x_m, t_len)?;
                let k_raw = linear_rows(shards, &format!("{mp}.attention.wk"), &x_m, t_len)?;
                let v_raw = linear_rows(shards, &format!("{mp}.attention.wv"), &x_m, t_len)?;
                let og = linear_rows(shards, &format!("{mp}.attention.wo_gate"), &x_m, t_len)?;
                let dec_raw = linear_rows(shards, &format!("{mp}.attention.w_decay"), &x_m, t_len)?;
                let bet_raw = linear_rows(shards, &format!("{mp}.attention.w_beta"), &x_m, t_len)?;
                let q_cw = load_vec_f32(shards, &format!("{mp}.attention.q_conv1d.weight"))?;
                let k_cw = load_vec_f32(shards, &format!("{mp}.attention.k_conv1d.weight"))?;
                let v_cw = load_vec_f32(shards, &format!("{mp}.attention.v_conv1d.weight"))?;
                let a_log = load_vec_f32(shards, &format!("{mp}.attention.decay.A_log"))?;
                let dt_b = load_vec_f32(shards, &format!("{mp}.attention.decay.dt_bias"))?;
                let o_nw = load_vec_f32(shards, &format!("{mp}.attention.o_norm.weight"))?;

                let mut q = conv1d_silu(&q_raw, &q_cw, t_len, h * 128);
                let mut k = conv1d_silu(&k_raw, &k_cw, t_len, h * hh * 128);
                let v = conv1d_silu(&v_raw, &v_cw, t_len, h * hh * 64);

                let inv_sqrt_128 = 128.0f32.sqrt().recip();
                for t in 0..t_len {
                    for hd in 0..h {
                        let qh = &mut q[(t * h + hd) * 128..(t * h + hd + 1) * 128];
                        let nrm = (qh.iter().map(|&u| u * u).sum::<f32>() + 1e-6)
                            .sqrt()
                            .recip()
                            * inv_sqrt_128;
                        for u in qh.iter_mut() {
                            *u *= nrm;
                        }
                        for hhi in 0..hh {
                            let kh = &mut k[((t * h + hd) * hh + hhi) * 128
                                ..((t * h + hd) * hh + hhi + 1) * 128];
                            let kn = (kh.iter().map(|&u| u * u).sum::<f32>() + 1e-6)
                                .sqrt()
                                .recip();
                            for u in kh.iter_mut() {
                                *u *= kn;
                            }
                        }
                    }
                }

                let mut s_state = vec![0.0f32; h * 64 * 128];
                let mut y_raw = vec![0.0f32; t_len * h * 64];
                for t in 0..t_len {
                    for hd in 0..h {
                        let d_in = dec_raw[t * h + hd] + dt_b[hd];
                        let sp = if d_in <= 20.0 {
                            (1.0 + d_in.exp()).ln()
                        } else {
                            d_in
                        };
                        let mut log_g = -a_log[hd].exp() * sp;
                        if let Some(lb) = cfg.gdp_decay_lower_bound {
                            log_g = log_g.max(lb);
                        }
                        let decay = log_g.exp();
                        let sh = &mut s_state[hd * 64 * 128..(hd + 1) * 64 * 128];
                        for u in sh.iter_mut() {
                            *u *= decay;
                        }
                        for hhi in 0..hh {
                            let kv = &k[((t * h + hd) * hh + hhi) * 128
                                ..((t * h + hd) * hh + hhi + 1) * 128];
                            let vv = &v[((t * h + hd) * hh + hhi) * 64
                                ..((t * h + hd) * hh + hhi + 1) * 64];
                            let beta = sigmoid(bet_raw[(t * h + hd) * hh + hhi]);
                            for r in 0..64 {
                                let sr = &mut sh[r * 128..(r + 1) * 128];
                                let mut pred = 0.0f32;
                                for c in 0..128 {
                                    pred += sr[c] * kv[c];
                                }
                                let delta = beta * (vv[r] - pred);
                                for c in 0..128 {
                                    sr[c] += delta * kv[c];
                                }
                            }
                        }
                        let qv = &q[(t * h + hd) * 128..(t * h + hd + 1) * 128];
                        let dst = &mut y_raw[(t * h + hd) * 64..(t * h + hd + 1) * 64];
                        for r in 0..64 {
                            let sr = &sh[r * 128..(r + 1) * 128];
                            let mut o = 0.0f32;
                            for c in 0..128 {
                                o += sr[c] * qv[c];
                            }
                            dst[r] = o;
                        }
                    }
                }
                // Mamba-2 gated RMSNorm (`norm_before_gate = false`, `group_size = 64`)
                let mut y_gated = vec![0.0f32; t_len * h * 64];
                for t in 0..t_len {
                    for hd in 0..h {
                        let base = (t * h + hd) * 64;
                        let mut ss = 0.0f32;
                        for c in 0..64 {
                            let g = y_raw[base + c] * silu(og[base + c]);
                            y_gated[base + c] = g;
                            ss += g * g;
                        }
                        let inv = (ss / 64.0 + cfg.norm_eps).sqrt().recip();
                        for c in 0..64 {
                            y_gated[base + c] = y_gated[base + c] * inv * o_nw[hd * 64 + c];
                        }
                    }
                }
                linear_rows(shards, &format!("{mp}.attention.wo"), &y_gated, t_len)?
            }
            Mistral5MixerKind::Dsa => {
                let nh = cfg.n_heads;
                let hd = cfg.head_dim;
                let q = linear_rows(shards, &format!("{mp}.attention.wq"), &x_m, t_len)?;
                let k = linear_rows(shards, &format!("{mp}.attention.wk"), &x_m, t_len)?;
                let v = linear_rows(shards, &format!("{mp}.attention.wv"), &x_m, t_len)?;
                let scale = (hd as f32).sqrt().recip();
                let mut o = vec![0.0f32; t_len * nh * hd];
                for t in 0..t_len {
                    for h in 0..nh {
                        let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                        let mut scores = vec![0.0f32; t + 1];
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..=t {
                            let kj = &k[j * hd..(j + 1) * hd];
                            let mut dot = 0.0f32;
                            for c in 0..hd {
                                dot += qh[c] * kj[c];
                            }
                            let sc = dot * scale;
                            scores[j] = sc;
                            if sc > mx {
                                mx = sc;
                            }
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let dst = &mut o[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                        for j in 0..=t {
                            let p = scores[j] / sum;
                            let vj = &v[j * hd..(j + 1) * hd];
                            for c in 0..hd {
                                dst[c] += p * vj[c];
                            }
                        }
                    }
                }
                linear_rows(shards, &format!("{mp}.attention.wo"), &o, t_len)?
            }
        };

        let awl = load_vec_f32(
            shards,
            &format!("{mp}.attention_connection.writer.write_logit"),
        )?;
        let aret = load_vec_f32(
            shards,
            &format!("{mp}.attention_connection.writer.discount.retention_logit"),
        )?;
        wide_write(
            &mut streams,
            &m_out,
            &awl,
            &aret,
            cfg.wide_residual_max_forget,
            t_len,
            nr,
            d,
        );

        match b.ffn {
            Mistral5FfnKind::None => {}
            Mistral5FfnKind::Dense => {
                let fp = format!("layers.{}", b.dense_ffn_sublayer.unwrap_or(0));
                let frl = load_vec_f32(shards, &format!("{fp}.ffn_connection.reader.read_logit"))?;
                let fnw = load_vec_f32(shards, &format!("{fp}.ffn_norm.weight"))?;
                let xf = rmsnorm_rows(
                    &wide_read(&streams, &frl, t_len, nr, d),
                    &fnw,
                    t_len,
                    d,
                    cfg.norm_eps,
                );
                let mut h1 = linear_rows(shards, &format!("{fp}.ffn.ffn.w1"), &xf, t_len)?;
                for u in &mut h1 {
                    *u = clamped_relu2(*u, cfg.relu2_clamp_scale);
                }
                let f_out = linear_rows(shards, &format!("{fp}.ffn.ffn.w2"), &h1, t_len)?;
                let fwl = load_vec_f32(shards, &format!("{fp}.ffn_connection.writer.write_logit"))?;
                let fret = load_vec_f32(
                    shards,
                    &format!("{fp}.ffn_connection.writer.discount.retention_logit"),
                )?;
                wide_write(
                    &mut streams,
                    &f_out,
                    &fwl,
                    &fret,
                    cfg.wide_residual_max_forget,
                    t_len,
                    nr,
                    d,
                );
            }
            Mistral5FfnKind::ShortcutMoE => {
                let frl = load_vec_f32(shards, &format!("{mp}.ffn_connection.reader.read_logit"))?;
                let fnw = load_vec_f32(shards, &format!("{mp}.ffn_norm.weight"))?;
                let xf = rmsnorm_rows(
                    &wide_read(&streams, &frl, t_len, nr, d),
                    &fnw,
                    t_len,
                    d,
                    cfg.norm_eps,
                );
                let xs = shortcut_in.as_deref().unwrap_or(&xf);

                let mut sh1 = linear_rows(shards, &format!("{mp}.shared_experts.w1"), &xf, t_len)?;
                for u in &mut sh1 {
                    *u = clamped_relu2(*u, cfg.relu2_clamp_scale);
                }
                let sh_out = linear_rows(shards, &format!("{mp}.shared_experts.w2"), &sh1, t_len)?;

                let r_logits = linear_rows(shards, &format!("{mp}.gate"), xs, t_len)?;
                let r_bias = load_vec_f32(shards, &format!("{mp}.router_biases"))?;
                let latent_in =
                    linear_rows(shards, &format!("{mp}.routed_expert_down_proj"), xs, t_len)?;
                let lat_dim = cfg.moe_latent_dim;
                let inter_dim = cfg.moe_expert_hidden_dim;
                let is_q3 = shards.get(&format!("{mp}.experts.0.w1.qweight")).is_some();

                let mut routed_lat = vec![0.0f32; t_len * lat_dim];
                for t in 0..t_len {
                    let row = &r_logits[t * cfg.moe_num_experts..(t + 1) * cfg.moe_num_experts];
                    let mut scored: Vec<(usize, f32, f32)> = row
                        .iter()
                        .enumerate()
                        .map(|(e, &lg)| {
                            let sc = sigmoid(lg);
                            let key = if cfg.moe_bias_on_score {
                                sc + r_bias[e]
                            } else {
                                lg + r_bias[e]
                            };
                            (e, key, sc)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    scored.truncate(cfg.moe_top_k);
                    let sum_sc: f32 = scored.iter().map(|&(_, _, s)| s).sum();
                    let inv = if sum_sc > 0.0 {
                        cfg.moe_routed_scale / sum_sc
                    } else {
                        0.0
                    };
                    let x_lat = &latent_in[t * lat_dim..(t + 1) * lat_dim];
                    let dst = &mut routed_lat[t * lat_dim..(t + 1) * lat_dim];
                    for (eid, _, sc) in scored {
                        let rw = sc * inv;
                        let mut mid = if is_q3 {
                            expert_matvec_q3(
                                shards.tensor_bytes(&format!("{mp}.experts.{eid}.w1.qweight"))?,
                                shards.tensor_bytes(&format!("{mp}.experts.{eid}.w1.scales"))?,
                                shards.tensor_bytes(&format!("{mp}.experts.{eid}.w1.biases"))?,
                                x_lat,
                                inter_dim,
                                lat_dim,
                            )
                        } else {
                            expert_matvec_mxfp4(
                                shards.tensor_bytes(&format!("{mp}.experts.{eid}.w1.weight"))?,
                                shards
                                    .tensor_bytes(&format!("{mp}.experts.{eid}.w1.weight_scale"))?,
                                x_lat,
                                inter_dim,
                                lat_dim,
                            )
                        };
                        for u in &mut mid {
                            *u = clamped_relu2(*u, cfg.relu2_clamp_scale);
                        }
                        let out_e = if is_q3 {
                            expert_matvec_q3(
                                shards.tensor_bytes(&format!("{mp}.experts.{eid}.w2.qweight"))?,
                                shards.tensor_bytes(&format!("{mp}.experts.{eid}.w2.scales"))?,
                                shards.tensor_bytes(&format!("{mp}.experts.{eid}.w2.biases"))?,
                                &mid,
                                lat_dim,
                                inter_dim,
                            )
                        } else {
                            expert_matvec_mxfp4(
                                shards.tensor_bytes(&format!("{mp}.experts.{eid}.w2.weight"))?,
                                shards
                                    .tensor_bytes(&format!("{mp}.experts.{eid}.w2.weight_scale"))?,
                                &mid,
                                lat_dim,
                                inter_dim,
                            )
                        };
                        for c in 0..lat_dim {
                            dst[c] += rw * out_e[c];
                        }
                    }
                }
                let lnorm_w = load_vec_f32(shards, &format!("{mp}.routed_expert_norm.weight"))?;
                let normed_lat = rmsnorm_rows(&routed_lat, &lnorm_w, t_len, lat_dim, cfg.norm_eps);
                let routed_out = linear_rows(
                    shards,
                    &format!("{mp}.routed_expert_up_proj"),
                    &normed_lat,
                    t_len,
                )?;
                let mut sum_ffn = vec![0.0f32; t_len * d];
                for i in 0..sum_ffn.len() {
                    sum_ffn[i] = routed_out[i] + sh_out[i];
                }
                let fwl = load_vec_f32(shards, &format!("{mp}.ffn_connection.writer.write_logit"))?;
                let fret = load_vec_f32(
                    shards,
                    &format!("{mp}.ffn_connection.writer.discount.retention_logit"),
                )?;
                wide_write(
                    &mut streams,
                    &sum_ffn,
                    &fwl,
                    &fret,
                    cfg.wide_residual_max_forget,
                    t_len,
                    nr,
                    d,
                );
            }
        }
    }

    let rdl = load_vec_f32(shards, "wide_residual_readout.read_logit")?;
    let fnw = load_vec_f32(shards, "norm.weight")?;
    let final_h = rmsnorm_rows(
        &wide_read(&streams, &rdl, t_len, nr, d),
        &fnw,
        t_len,
        d,
        cfg.norm_eps,
    );
    let last_h = final_h[(t_len - 1) * d..t_len * d].to_vec();
    let last_logits = linear_rows(shards, "output", &last_h, 1)?;
    Ok((last_h, last_logits))
}

#[derive(Debug, Serialize)]
struct CpuOracleReport {
    model_dir: String,
    kv_mode: String,
    quantize_trunk_fp8: bool,
    prompt_tokens: usize,
    cpu_oracle_ms: f64,
    metal4_prefill_ms: f64,
    hidden_cosine_sim: f64,
    hidden_max_abs_diff: f32,
    kl_cpu_vs_metal4: f64,
    top1_cpu: (u32, f32),
    top1_metal4: (u32, f32),
    top1_match: bool,
    top5_cpu: Vec<(u32, f32)>,
    top5_metal4: Vec<(u32, f32)>,
}

fn topk_logits(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut v: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &val)| (u32::try_from(i).unwrap_or(0), val))
        .collect();
    v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(k);
    v
}

/// Runs independent pure-Rust FP32 CPU reference vs OXIL Direct Metal 4 on an 8-token prompt.
pub fn run_mistral5_cpu_oracle(
    model_dir: &Path,
    kv_mode: Mistral5KvMode,
    quantize_trunk_fp8: bool,
    kl_fn: fn(&[f32], &[f32]) -> (f64, bool),
) -> Result<(), Box<dyn Error>> {
    let cfg = Mistral5Config::load(model_dir)?;
    let shards = Mistral5ShardSet::open(model_dir)?;
    // Use an 8-token real Tekken prompt (`<s> [INST] Write Python dijkstra [/INST]`)
    let model = Mistral5Model::load(
        model_dir,
        Mistral5LoadOptions {
            kv_mode,
            enable_mtp: false,
            quantize_trunk_fp8,
            ..Mistral5LoadOptions::default()
        },
    )?;
    let mut prompt: Vec<u32> = model
        .tokenizer
        .encode_ordinary("Write Python dijkstra")
        .into_iter()
        .map(|t| t.0)
        .collect();
    prompt.insert(0, model.tokenizer.bos_id().0);
    prompt.insert(1, 3); // [INST]
    prompt.push(4); // [/INST]

    let t_cpu = Instant::now();
    let (cpu_h, cpu_logits) = run_cpu_fp32_forward(&cfg, &shards, &prompt)?;
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

    model.reset_cache()?;
    let (_tok, m4_logits, m4_ms) = model.prefill(&prompt, 64, true, false)?;
    let m4_h = model.copy_last_hidden()?;

    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_diff = 0.0f32;
    for i in 0..cpu_h.len().min(m4_h.len()) {
        let a = f64::from(cpu_h[i]);
        let b = f64::from(m4_h[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_diff = max_diff.max((cpu_h[i] - m4_h[i]).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    let (kl, top1_match) = kl_fn(&cpu_logits, &m4_logits);
    let top5_cpu = topk_logits(&cpu_logits, 5);
    let top5_m4 = topk_logits(&m4_logits, 5);
    let report = CpuOracleReport {
        model_dir: model_dir.display().to_string(),
        kv_mode: match kv_mode {
            Mistral5KvMode::Fp8 => "fp8".to_owned(),
            Mistral5KvMode::Tq4 => "tq4".to_owned(),
        },
        quantize_trunk_fp8,
        prompt_tokens: prompt.len(),
        cpu_oracle_ms: cpu_ms,
        metal4_prefill_ms: m4_ms,
        hidden_cosine_sim: cos,
        hidden_max_abs_diff: max_diff,
        kl_cpu_vs_metal4: kl,
        top1_cpu: top5_cpu[0],
        top1_metal4: top5_m4[0],
        top1_match,
        top5_cpu,
        top5_metal4: top5_m4,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
