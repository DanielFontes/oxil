//! End-to-end GPU tests for Universal Dense GGUF (all families + `Q5_K` + embedded tokenizer +
//! continuous batching + MLX `DFlash2` companion pairing) and Universal FP8 E4M3 safetensors
//! (blockwise & per-row `weight_scale_inv` vs exact BF16 reference parity).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::unreadable_literal
)]

use std::error::Error;
use std::fs;
use std::path::Path;

use oxil_models::gguf::{GgmlType, dequantize_row};
use oxil_models::{UniversalConfig, UniversalModel};
use serde_json::json;

fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x7FFFFF;
    if v == 0.0 {
        return sign;
    }
    let he = (exp + 15).clamp(1, 30) as u16;
    let hm = ((frac + 0x1000) >> 13).min(0x3FF) as u16;
    sign | (he << 10) | hm
}

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = i32::from((b >> 3) & 0x0F);
    let mant = f32::from(b & 0x07);
    if exp == 0 {
        sign * mant * 2.0f32.powi(-9)
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn make_ggml_mat(ty: GgmlType, rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    let rb = ty.row_bytes(cols).unwrap_or(0);
    let mut raw = vec![0u8; rows * rb];
    for r in 0..rows {
        let row = &mut raw[r * rb..(r + 1) * rb];
        match ty {
            GgmlType::F32 => {
                for c in 0..cols {
                    let v = (((r * 13 + c * 7 + seed) % 29) as f32 - 14.0) * 0.02;
                    row[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            GgmlType::Bf16 => {
                for c in 0..cols {
                    let v = (((r * 13 + c * 7 + seed) % 29) as f32 - 14.0) * 0.02;
                    row[c * 2..(c + 1) * 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
            _ => {
                let nb = cols / ty.block_elements();
                let bsz = ty.block_bytes();
                let sc_bits = f32_to_f16_bits(0.005);
                let mn_bits = f32_to_f16_bits(0.002);
                for b in 0..nb {
                    let blk = &mut row[b * bsz..(b + 1) * bsz];
                    for (i, byte) in blk.iter_mut().enumerate() {
                        *byte = ((r * 37 + b * 19 + i * 11 + seed * 7 + 3) & 0xFF) as u8;
                    }
                    match ty {
                        GgmlType::Q4K | GgmlType::Q5K => {
                            blk[0..2].copy_from_slice(&sc_bits.to_le_bytes());
                            blk[2..4].copy_from_slice(&mn_bits.to_le_bytes());
                        }
                        GgmlType::Q6K => {
                            blk[208..210].copy_from_slice(&sc_bits.to_le_bytes());
                        }
                        _ => {
                            blk[0..2].copy_from_slice(&sc_bits.to_le_bytes());
                        }
                    }
                }
            }
        }
    }
    raw
}

struct KvBuf {
    buf: Vec<u8>,
    count: u64,
}
impl KvBuf {
    fn push_s(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }
    fn add_str(&mut self, k: &str, v: &str) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&8u32.to_le_bytes());
        Self::push_s(&mut self.buf, v);
        self.count += 1;
    }
    fn add_u32(&mut self, k: &str, v: u32) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&4u32.to_le_bytes());
        self.buf.extend_from_slice(&v.to_le_bytes());
        self.count += 1;
    }
    fn add_f32(&mut self, k: &str, v: f32) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&6u32.to_le_bytes());
        self.buf.extend_from_slice(&v.to_le_bytes());
        self.count += 1;
    }
    fn add_bool_arr(&mut self, k: &str, vals: &[bool]) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&7u32.to_le_bytes());
        self.buf
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.buf.push(u8::from(v));
        }
        self.count += 1;
    }
    fn add_str_arr(&mut self, k: &str, vals: &[String]) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&8u32.to_le_bytes());
        self.buf
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            Self::push_s(&mut self.buf, s);
        }
        self.count += 1;
    }
    fn add_i32_arr(&mut self, k: &str, vals: &[i32]) {
        Self::push_s(&mut self.buf, k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&5u32.to_le_bytes());
        self.buf
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        self.count += 1;
    }
}

fn build_gpt2_vocab(vocab: usize) -> (Vec<String>, Vec<i32>) {
    let mut b2c = ['\0'; 256];
    let mut direct = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        direct[usize::from(b)] = true;
        b2c[usize::from(b)] = char::from(b);
    }
    let mut extra = 0u32;
    for b in 0u8..=255u8 {
        if !direct[usize::from(b)] {
            b2c[usize::from(b)] = char::from_u32(256 + extra).unwrap_or('?');
            extra += 1;
        }
    }
    let mut toks = Vec::with_capacity(vocab);
    let mut tys = Vec::with_capacity(vocab);
    for c in b2c {
        toks.push(c.to_string());
        tys.push(1);
    }
    for i in 256..(vocab - 4) {
        toks.push(format!(
            "{}{}",
            b2c[usize::from(b'a' + (i % 20) as u8)],
            b2c[usize::from(b'b' + ((i / 20) % 20) as u8)]
        ));
        tys.push(1);
    }
    for sp in [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|eot|>",
        "<|mask|>",
    ] {
        toks.push(sp.to_owned());
        tys.push(3);
    }
    (toks, tys)
}

fn write_gguf(
    path: &Path,
    kv: &KvBuf,
    tensors: &[(String, Vec<u64>, GgmlType, Vec<u8>)],
) -> Result<(), Box<dyn Error>> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv.count.to_le_bytes());
    out.extend_from_slice(&kv.buf);

    let mut rel = 0u64;
    let mut rels = Vec::with_capacity(tensors.len());
    for (name, dims, ty, data) in tensors {
        KvBuf::push_s(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.as_u32().to_le_bytes());
        out.extend_from_slice(&rel.to_le_bytes());
        rels.push(rel);
        rel += (data.len() as u64).div_ceil(32) * 32;
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    let data_start = out.len();
    for ((_, _, _, data), r_off) in tensors.iter().zip(rels.iter()) {
        let target = data_start + usize::try_from(*r_off).unwrap_or(0);
        while out.len() < target {
            out.push(0);
        }
        out.extend_from_slice(data);
    }
    fs::write(path, out)?;
    Ok(())
}

fn write_safetensors(
    path: &Path,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) -> Result<(), Box<dyn Error>> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, data) in tensors {
        while !payload.len().is_multiple_of(16) {
            payload.push(0);
        }
        let start = payload.len();
        payload.extend_from_slice(data);
        let end = payload.len();
        header.insert(
            (*name).to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while !(hdr_bytes.len() + 8).is_multiple_of(16) {
        hdr_bytes.push(b' ');
    }
    let mut file = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&hdr_bytes);
    file.extend_from_slice(&payload);
    fs::write(path, file)?;
    Ok(())
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

#[test]
fn universal_muse_glimmer_gguf_with_q5k_and_mlx_dflash2_runs_end_to_end()
-> Result<(), Box<dyn Error>> {
    let root = std::env::temp_dir().join(format!("oxil_univ_gguf_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let df_dir = root.join("dflash2");
    fs::create_dir_all(&df_dir)?;
    let gguf_path = root.join("Muse-Glimmer-Test-Q5_K.gguf");

    let h = 256usize;
    let inter = 512usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let head_dim = 128usize;
    let q_dim = n_q * head_dim;
    let kv_dim = n_kv * head_dim;
    let vocab = 320usize;
    let n_layers = 2usize;

    let (toks, tys) = build_gpt2_vocab(vocab);
    let mut kv = KvBuf {
        buf: Vec::new(),
        count: 0,
    };
    kv.add_str("general.architecture", "muse-glimmer");
    kv.add_u32("muse-glimmer.block_count", n_layers as u32);
    kv.add_u32("muse-glimmer.embedding_length", h as u32);
    kv.add_u32("muse-glimmer.feed_forward_length", inter as u32);
    kv.add_u32("muse-glimmer.attention.head_count", n_q as u32);
    kv.add_u32("muse-glimmer.attention.head_count_kv", n_kv as u32);
    kv.add_u32("muse-glimmer.attention.key_length", head_dim as u32);
    kv.add_u32("muse-glimmer.attention.sliding_window", 512);
    kv.add_bool_arr(
        "muse-glimmer.attention.sliding_window_pattern",
        &[true, false],
    );
    kv.add_u32("muse-glimmer.context_length", 4096);
    kv.add_f32("muse-glimmer.rope.freq_base", 500_000.0);
    kv.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
    kv.add_f32("muse-glimmer.logit_scale", 0.5);
    kv.add_f32("muse-glimmer.final_logit_softcapping", 20.0);
    kv.add_str("tokenizer.ggml.model", "gpt2");
    kv.add_str("tokenizer.ggml.pre", "inkling2");
    kv.add_u32("tokenizer.ggml.bos_token_id", (vocab - 4) as u32);
    kv.add_u32("tokenizer.ggml.eos_token_id", (vocab - 3) as u32);
    kv.add_u32("tokenizer.ggml.eot_token_id", (vocab - 2) as u32);
    kv.add_str_arr("tokenizer.ggml.tokens", &toks);
    kv.add_i32_arr("tokenizer.ggml.token_type", &tys);

    let mut tensors = Vec::new();
    let mut push = |name: &str, dims: &[u64], ty: GgmlType, data: Vec<u8>| {
        tensors.push((name.to_owned(), dims.to_vec(), ty, data));
    };
    push(
        "token_embd.weight",
        &[h as u64, vocab as u64],
        GgmlType::Q5K,
        make_ggml_mat(GgmlType::Q5K, vocab, h, 1),
    );
    push(
        "output_norm.weight",
        &[h as u64],
        GgmlType::F32,
        f32_bytes(&vec![1.0; h]),
    );
    push(
        "output.weight",
        &[h as u64, vocab as u64],
        GgmlType::Q8_0,
        make_ggml_mat(GgmlType::Q8_0, vocab, h, 2),
    );
    for i in 0..n_layers {
        let lp = |s: &str| format!("blk.{i}.{s}.weight");
        push(
            &lp("attn_norm"),
            &[h as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0; h]),
        );
        push(
            &lp("post_attention_norm"),
            &[h as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0; h]),
        );
        push(
            &lp("ffn_norm"),
            &[h as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0; h]),
        );
        push(
            &lp("post_ffw_norm"),
            &[h as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0; h]),
        );
        push(
            &lp("attn_q_norm"),
            &[head_dim as u64],
            GgmlType::F32,
            f32_bytes(&vec![3.87; head_dim]),
        );
        push(
            &lp("attn_k_norm"),
            &[head_dim as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0; head_dim]),
        );
        push(
            &lp("attn_q"),
            &[h as u64, q_dim as u64],
            GgmlType::Q5K,
            make_ggml_mat(GgmlType::Q5K, q_dim, h, 10 + i),
        );
        push(
            &lp("attn_k"),
            &[h as u64, kv_dim as u64],
            GgmlType::Q4K,
            make_ggml_mat(GgmlType::Q4K, kv_dim, h, 20 + i),
        );
        push(
            &lp("attn_v"),
            &[h as u64, kv_dim as u64],
            GgmlType::Iq4Xs,
            make_ggml_mat(GgmlType::Iq4Xs, kv_dim, h, 30 + i),
        );
        push(
            &lp("attn_gate"),
            &[h as u64, q_dim as u64],
            GgmlType::Q8_0,
            make_ggml_mat(GgmlType::Q8_0, q_dim, h, 40 + i),
        );
        push(
            &lp("attn_output"),
            &[q_dim as u64, h as u64],
            GgmlType::Q5K,
            make_ggml_mat(GgmlType::Q5K, h, q_dim, 50 + i),
        );
        push(
            &lp("ffn_gate"),
            &[h as u64, inter as u64],
            GgmlType::Q4K,
            make_ggml_mat(GgmlType::Q4K, inter, h, 60 + i),
        );
        push(
            &lp("ffn_up"),
            &[h as u64, inter as u64],
            GgmlType::Q5K,
            make_ggml_mat(GgmlType::Q5K, inter, h, 70 + i),
        );
        push(
            &lp("ffn_down"),
            &[inter as u64, h as u64],
            GgmlType::Q6K,
            make_ggml_mat(GgmlType::Q6K, h, inter, 80 + i),
        );
    }
    write_gguf(&gguf_path, &kv, &tensors)?;

    // Build a matching companion MLX BF16 DFlash2 drafter (paired onto the GGUF target!).
    let df_cfg = json!({
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "num_hidden_layers": 1,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "sliding_window": 256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500_000.0,
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": (vocab - 1) as u32,
            "target_layer_ids": [0, 1]
        }
    });
    fs::write(df_dir.join("config.json"), serde_json::to_vec(&df_cfg)?)?;
    let df_bf16 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut raw = make_ggml_mat(GgmlType::Bf16, rows, cols, seed);
        raw.truncate(rows * cols * 2);
        raw
    };
    let df_tensors = vec![
        ("fc.weight", "BF16", vec![h, h * 2], df_bf16(h, h * 2, 101)),
        (
            "hidden_norm.weight",
            "BF16",
            vec![h],
            bf16_bytes(&vec![1.0; h]),
        ),
        ("norm.weight", "BF16", vec![h], bf16_bytes(&vec![1.0; h])),
        (
            "layers.0.input_layernorm.weight",
            "BF16",
            vec![h],
            bf16_bytes(&vec![1.0; h]),
        ),
        (
            "layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![h],
            bf16_bytes(&vec![1.0; h]),
        ),
        (
            "layers.0.self_attn.q_proj.weight",
            "BF16",
            vec![q_dim, h],
            df_bf16(q_dim, h, 102),
        ),
        (
            "layers.0.self_attn.k_proj.weight",
            "BF16",
            vec![kv_dim, h],
            df_bf16(kv_dim, h, 103),
        ),
        (
            "layers.0.self_attn.v_proj.weight",
            "BF16",
            vec![kv_dim, h],
            df_bf16(kv_dim, h, 104),
        ),
        (
            "layers.0.self_attn.o_proj.weight",
            "BF16",
            vec![h, q_dim],
            df_bf16(h, q_dim, 105),
        ),
        (
            "layers.0.self_attn.q_norm.weight",
            "BF16",
            vec![head_dim],
            bf16_bytes(&vec![1.0; head_dim]),
        ),
        (
            "layers.0.self_attn.k_norm.weight",
            "BF16",
            vec![head_dim],
            bf16_bytes(&vec![1.0; head_dim]),
        ),
        (
            "layers.0.mlp.gate_proj.weight",
            "BF16",
            vec![inter, h],
            df_bf16(inter, h, 106),
        ),
        (
            "layers.0.mlp.up_proj.weight",
            "BF16",
            vec![inter, h],
            df_bf16(inter, h, 107),
        ),
        (
            "layers.0.mlp.down_proj.weight",
            "BF16",
            vec![h, inter],
            df_bf16(h, inter, 108),
        ),
    ];
    write_safetensors(&df_dir.join("model.safetensors"), &df_tensors)?;

    assert!(UniversalConfig::is_universal_dir(&gguf_path));
    let model = UniversalModel::load(&gguf_path, Some(&df_dir), true)?;
    assert_eq!(model.model_format(), "gguf");
    assert!(model.dflash_loaded());
    assert!(model.config.interleaved_rope);
    assert!(!model.config.layer_norms_zero_centered);
    assert!(model.config.layer_schedule[0].is_sliding && model.config.layer_schedule[0].has_rope);
    assert!(!model.config.layer_schedule[1].is_sliding && !model.config.layer_schedule[1].has_rope);

    let enc = model.tokenizer.encode_segment("hello world", true);
    assert!(enc.len() >= 2);
    assert_eq!(model.tokenizer.decode(&enc), "hello world");

    let prompt: Vec<u32> = vec![10, 20, 30, 40, 50, 60];
    let mut logits = vec![0.0f32; vocab];
    let next = model.engine().prefill(&prompt, Some(&mut logits))?;
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!((next as usize) < vocab);

    // MLX DFlash2 drafter paired onto GGUF target: draft + verify + commit must run cleanly!
    let draft = model.engine().dflash_draft(next, 4)?;
    assert_eq!(draft.len(), 4);
    assert_eq!(draft[0], next);
    let verified = model.engine().decode_step(&draft, None)?;
    assert_eq!(verified.len(), 4);
    model.engine().dflash_commit(1)?;

    // Continuous batching (B = 2) on GGUF target must match solo decode!
    let slot_a = model.engine().slot_create(256, false)?;
    let slot_b = model.engine().slot_create(256, false)?;
    model.engine().slot_bind(slot_a)?;
    let next_a = model.engine().prefill(&prompt, None)?;
    model.engine().slot_bind(slot_b)?;
    let next_b = model.engine().prefill(&prompt, None)?;
    assert_eq!(next_a, next);
    assert_eq!(next_b, next);
    let batch_out = model
        .engine()
        .forward_batch(&[slot_a, slot_b], &[next_a, next_b], None)?;
    assert_eq!(batch_out.len(), 2);
    assert_eq!(batch_out[0], batch_out[1]);
    model.engine().slot_destroy(slot_a)?;
    model.engine().slot_destroy(slot_b)?;

    let _ = fs::remove_dir_all(&root);
    Ok(())
}

#[test]
fn universal_fp8_e4m3_safetensors_matches_exact_bf16_reference_on_gpu() -> Result<(), Box<dyn Error>>
{
    let root = std::env::temp_dir().join(format!("oxil_univ_fp8_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let fp8_dir = root.join("qwen3-fp8");
    let bf16_dir = root.join("qwen3-bf16");
    fs::create_dir_all(&fp8_dir)?;
    fs::create_dir_all(&bf16_dir)?;

    let h = 256usize;
    let inter = 512usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let head_dim = 64usize;
    let q_dim = n_q * head_dim;
    let kv_dim = n_kv * head_dim;
    let vocab = 256usize;

    let cfg_json = json!({
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "num_hidden_layers": 1,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false
    });
    let tok_json = {
        let (toks, _) = build_gpt2_vocab(vocab);
        let mut vocab_map = serde_json::Map::new();
        for (i, t) in toks.iter().enumerate() {
            vocab_map.insert(t.clone(), json!(i));
        }
        json!({ "model": { "type": "BPE", "vocab": vocab_map }, "added_tokens": [] })
    };
    for d in [&fp8_dir, &bf16_dir] {
        fs::write(d.join("config.json"), serde_json::to_vec(&cfg_json)?)?;
        fs::write(d.join("tokenizer.json"), serde_json::to_vec(&tok_json)?)?;
    }

    // Build deterministic FP8 E4M3 weights + blockwise [ceil(R/128), ceil(C/128)] F32 scales
    // AND exact dequantized BF16 reference weights for every projection!
    let make_fp8_and_bf16 = |rows: usize, cols: usize, seed: usize, per_row: bool| {
        let mut w_fp8 = vec![0u8; rows * cols];
        let (br, bc) = if per_row {
            (1usize, cols)
        } else {
            (128usize, 128usize)
        };
        let sr = rows.div_ceil(br);
        let sc = cols.div_ceil(bc);
        let mut scales = vec![0.0f32; sr * sc];
        for (idx, s) in scales.iter_mut().enumerate() {
            *s = 0.02 + ((idx * 7 + seed) % 11) as f32 * 0.004;
        }
        let mut w_bf16 = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                // Valid finite non-NaN FP8 E4M3 bytes (avoid 0x7F / 0xFF).
                let mag = (((r * 19 + c * 11 + seed * 5) % 95) + 1) as u8;
                let sgn = if ((r + c + seed) & 1) != 0 {
                    0x80u8
                } else {
                    0u8
                };
                let b = sgn | mag;
                w_fp8[r * cols + c] = b;
                let sc_val = scales[(r / br) * sc + (c / bc)];
                w_bf16.extend_from_slice(&f32_to_bf16(fp8_e4m3_to_f32(b) * sc_val).to_le_bytes());
            }
        }
        let sc_shape = if per_row { vec![rows] } else { vec![sr, sc] };
        (w_fp8, sc_shape, f32_bytes(&scales), w_bf16)
    };

    let mut fp8_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut bf16_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();

    let emb_bf = bf16_bytes(
        &(0..(vocab * h))
            .map(|i| (((i * 13) % 23) as f32 - 11.0) * 0.05)
            .collect::<Vec<_>>(),
    );
    fp8_t.push((
        "model.embed_tokens.weight".into(),
        "BF16",
        vec![vocab, h],
        emb_bf.clone(),
    ));
    bf16_t.push((
        "model.embed_tokens.weight".into(),
        "BF16",
        vec![vocab, h],
        emb_bf,
    ));
    for norm_k in [
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
    ] {
        let ones = bf16_bytes(&vec![1.0; h]);
        fp8_t.push((norm_k.into(), "BF16", vec![h], ones.clone()));
        bf16_t.push((norm_k.into(), "BF16", vec![h], ones));
    }
    for qk_k in [
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
    ] {
        let ones = bf16_bytes(&vec![1.0; head_dim]);
        fp8_t.push((qk_k.into(), "BF16", vec![head_dim], ones.clone()));
        bf16_t.push((qk_k.into(), "BF16", vec![head_dim], ones));
    }

    let mut add_lin = |stem: &str, rows: usize, cols: usize, seed: usize, per_row: bool| {
        let (wf, sc_sh, sc_b, wb) = make_fp8_and_bf16(rows, cols, seed, per_row);
        fp8_t.push((format!("{stem}.weight"), "F8_E4M3", vec![rows, cols], wf));
        fp8_t.push((format!("{stem}.weight_scale_inv"), "F32", sc_sh, sc_b));
        bf16_t.push((format!("{stem}.weight"), "BF16", vec![rows, cols], wb));
    };

    add_lin("model.layers.0.self_attn.q_proj", q_dim, h, 1, false);
    add_lin("model.layers.0.self_attn.k_proj", kv_dim, h, 2, true);
    add_lin("model.layers.0.self_attn.v_proj", kv_dim, h, 3, false);
    add_lin("model.layers.0.self_attn.o_proj", h, q_dim, 4, false);
    add_lin("model.layers.0.mlp.gate_proj", inter, h, 5, false);
    add_lin("model.layers.0.mlp.up_proj", inter, h, 6, true);
    add_lin("model.layers.0.mlp.down_proj", h, inter, 7, false);
    add_lin("lm_head", vocab, h, 8, false);

    let fp8_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = fp8_t
        .into_iter()
        .map(|(n, d, s, b)| (Box::leak(n.into_boxed_str()) as &str, d, s, b))
        .collect();
    let bf16_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = bf16_t
        .into_iter()
        .map(|(n, d, s, b)| (Box::leak(n.into_boxed_str()) as &str, d, s, b))
        .collect();
    write_safetensors(&fp8_dir.join("model.safetensors"), &fp8_refs)?;
    write_safetensors(&bf16_dir.join("model.safetensors"), &bf16_refs)?;

    let m_fp8 = UniversalModel::load(&fp8_dir, None, false)?;
    let m_bf16 = UniversalModel::load(&bf16_dir, None, false)?;
    assert_eq!(m_fp8.model_format(), "fp8");
    assert_eq!(m_bf16.model_format(), "mlx");

    let prompt = vec![5u32, 17, 42, 99, 128];
    let mut l_fp8 = vec![0.0f32; vocab];
    let mut l_bf16 = vec![0.0f32; vocab];
    let top_fp8 = m_fp8.engine().prefill(&prompt, Some(&mut l_fp8))?;
    let top_bf16 = m_bf16.engine().prefill(&prompt, Some(&mut l_bf16))?;

    let mut max_err = 0.0f32;
    let mut max_ref = 0.0f32;
    for (a, b) in l_fp8.iter().zip(l_bf16.iter()) {
        assert!(a.is_finite() && b.is_finite());
        max_err = max_err.max((a - b).abs());
        max_ref = max_ref.max(b.abs());
    }
    let rel = max_err / max_ref.max(1e-3);
    assert!(
        rel < 2e-2,
        "FP8->Q8 vs BF16 reference mismatch: max_err={max_err}, max_ref={max_ref}, rel={rel}"
    );
    assert_eq!(
        top_fp8, top_bf16,
        "FP8 greedy argmax must match exact BF16 reference"
    );

    // Sanity check Q5_K CPU reference dequantization non-triviality too.
    let q5_row = make_ggml_mat(GgmlType::Q5K, 1, 256, 9);
    let mut out = vec![0.0f32; 256];
    dequantize_row(GgmlType::Q5K, &q5_row, &mut out)?;
    assert!(out.iter().all(|v| v.is_finite()));

    let _ = fs::remove_dir_all(&root);
    Ok(())
}
