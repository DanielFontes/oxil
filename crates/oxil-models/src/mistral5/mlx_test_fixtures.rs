//! Synthetic paired native + MLX Mistral 5 (`mistral_large5`) checkpoint fixture helpers.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::expect_used
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use super::mlx_test_quant::{self as quant, MlxQuant};

pub(super) const DIM: usize = 256;
pub(super) const HIDDEN_DIM: usize = 512;
pub(super) const N_HEADS: usize = 4;
pub(super) const N_KV_HEADS: usize = 1;
pub(super) const HEAD_DIM: usize = 256;
pub(super) const NUM_RES: usize = 3;
pub(super) const GDP_HEADS: usize = 2;
pub(super) const GDP_HH: usize = 3;
pub(super) const GDP_QK_DIM: usize = 128;
pub(super) const GDP_V_DIM: usize = 64;
pub(super) const GDP_CONV_K: usize = 4;
pub(super) const DSA_IDX_HEADS: usize = 4;
pub(super) const DSA_IDX_DIM: usize = 128;
pub(super) const DSA_TOPK: usize = 64;
pub(super) const NUM_EXPERTS: usize = 4;
pub(super) const TOP_K: usize = 2;
pub(super) const LATENT_DIM: usize = 128;
pub(super) const EXPERT_INTER: usize = 256;
pub(super) const VOCAB_SIZE: usize = 512;
pub(super) const NUM_SPECIAL: usize = 16;

pub(super) fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

pub(super) fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

pub(super) fn det_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        out.push((u - 0.5) * 2.0 * scale);
    }
    out
}

pub(super) fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

pub(super) fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Quantizes `[rows, cols]` (`cols % 64 == 0`) to exact MLX Affine Q8 (`gs=64`, `U32` weights).
pub(super) fn quantize_affine_q8(
    vals: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(vals.len(), rows * cols);
    assert_eq!(cols % 64, 0);
    let n_groups = cols / 64;
    let mut w_u8 = vec![0u8; rows * cols];
    let mut sc_b = Vec::with_capacity(rows * n_groups * 2);
    let mut bi_b = Vec::with_capacity(rows * n_groups * 2);
    for r in 0..rows {
        for g in 0..n_groups {
            let base = r * cols + g * 64;
            let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
            for c in 0..64 {
                let v = vals[base + c];
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let sc_bf = f32_to_bf16(((mx - mn) / 255.0).max(1e-7));
            let bi_bf = f32_to_bf16(mn);
            let sc_q = bf16_to_f32(sc_bf).max(1e-7);
            let bi_q = bf16_to_f32(bi_bf);
            sc_b.extend_from_slice(&sc_bf.to_le_bytes());
            bi_b.extend_from_slice(&bi_bf.to_le_bytes());
            for c in 0..64 {
                w_u8[base + c] = ((vals[base + c] - bi_q) / sc_q).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (w_u8, sc_b, bi_b)
}

fn det_mxfp4(seed: u64, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut w = Vec::with_capacity(rows * (cols / 2));
    for _ in 0..(rows * (cols / 2)) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        w.push((s >> 24) as u8);
    }
    let mut sc = Vec::with_capacity(rows * (cols / 32));
    for i in 0..(rows * (cols / 32)) {
        sc.push(120 + ((i.wrapping_add(seed as usize)) % 4) as u8);
    }
    (w, sc)
}

pub(super) struct StWriter {
    entries: BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
    /// `None` keeps the Q8 `gs=64` + MXFP4 layout.
    quant: Option<MlxQuant>,
    layouts_used: usize,
}

impl StWriter {
    pub(super) fn new() -> Self {
        Self::with_quant(None)
    }

    pub(super) fn with_quant(quant: Option<MlxQuant>) -> Self {
        Self {
            entries: BTreeMap::new(),
            quant,
            layouts_used: 0,
        }
    }

    pub(super) fn next_layout(&mut self) -> usize {
        self.layouts_used += 1;
        self.layouts_used - 1
    }

    /// Trunk weights as both checkpoints must hold them under this writer's quantization.
    pub(super) fn snap(&self, vals: Vec<f32>, cols: usize) -> Vec<f32> {
        match self.quant {
            Some(_) => quant::snap_trunk(&vals, cols),
            None => vals,
        }
    }

    pub(super) fn insert(
        &mut self,
        name: impl Into<String>,
        dtype: &str,
        shape: Vec<usize>,
        data: Vec<u8>,
    ) {
        self.entries
            .insert(name.into(), (dtype.to_owned(), shape, data));
    }

    pub(super) fn bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.insert(name, "BF16", shape, bf16_bytes(vals));
    }

    pub(super) fn f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        self.insert(name, "F32", shape, f32_bytes(vals));
    }

    pub(super) fn write_to(&self, path: &Path, target_mod16: usize) {
        let mut header = serde_json::Map::new();
        let mut blob = Vec::new();
        for (name, (dtype, shape, data)) in &self.entries {
            while !blob.len().is_multiple_of(16) {
                blob.push(0);
            }
            let start = blob.len();
            blob.extend_from_slice(data);
            let end = blob.len();
            header.insert(
                name.clone(),
                json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header)).expect("st json");
        while (8 + header_bytes.len()) % 16 != target_mod16 {
            header_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header_bytes.len() + blob.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&blob);
        fs::write(path, out).expect("write safetensors");
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn byte_to_gpt2_char(b: u8) -> char {
    let mut direct = [false; 256];
    for c in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        direct[usize::from(c)] = true;
    }
    if direct[usize::from(b)] {
        return char::from(b);
    }
    let idx = (0u8..b).filter(|&c| !direct[usize::from(c)]).count() as u32;
    char::from_u32(256 + idx).expect("valid unicode")
}

fn bytes_to_gpt2_str(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| byte_to_gpt2_char(b)).collect()
}

pub(super) fn write_tokenizers(nat_dir: &Path, mlx_dir: &Path) {
    let specials = [
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (5, "[THINK]"),
        (6, "[/THINK]"),
    ];
    let merges: [&[u8]; 6] = [b"he", b"ll", b"lo", b"hel", b"hello", b" world"];

    let mut tk_specials = Vec::new();
    let mut hf_added = Vec::new();
    let mut hf_vocab = serde_json::Map::new();
    for (rank, tok) in specials {
        tk_specials.push(json!({"rank": rank, "token_str": tok, "is_control": true}));
        hf_added.push(json!({"id": rank, "content": tok, "special": true}));
        hf_vocab.insert(tok.to_owned(), json!(rank));
    }

    let mut tk_vocab = Vec::new();
    for b in 0u8..=255u8 {
        let rank = usize::from(b);
        tk_vocab.push(json!({"rank": rank, "token_bytes": encode_base64(&[b])}));
        hf_vocab.insert(bytes_to_gpt2_str(&[b]), json!(NUM_SPECIAL + rank));
    }
    for (i, piece) in merges.iter().enumerate() {
        let rank = 256 + i;
        tk_vocab.push(json!({"rank": rank, "token_bytes": encode_base64(piece)}));
        hf_vocab.insert(bytes_to_gpt2_str(piece), json!(NUM_SPECIAL + rank));
    }

    let tekken = json!({
        "config": {
            "pattern": "",
            "num_vocab_tokens": VOCAB_SIZE,
            "default_vocab_size": VOCAB_SIZE,
            "default_num_special_tokens": NUM_SPECIAL,
            "version": "v15"
        },
        "vocab": tk_vocab,
        "special_tokens": tk_specials
    });
    fs::write(
        nat_dir.join("tekken.json"),
        serde_json::to_vec(&tekken).expect("tekken"),
    )
    .expect("write");

    let hf = json!({
        "version": "1.0",
        "added_tokens": hf_added,
        "model": { "type": "BPE", "vocab": Value::Object(hf_vocab), "merges": [] }
    });
    fs::write(
        mlx_dir.join("tokenizer.json"),
        serde_json::to_vec(&hf).expect("hf"),
    )
    .expect("write");
}

pub(super) fn add_q8_mlx(mlx: &mut StWriter, prefix: &str, vals: &[f32], rows: usize, cols: usize) {
    if let Some(q) = mlx.quant {
        quant::add_trunk(mlx, q, prefix, vals, rows, cols);
        return;
    }
    let (qw, qs, qb) = quantize_affine_q8(vals, rows, cols);
    mlx.insert(format!("{prefix}.weight"), "U32", vec![rows, cols / 4], qw);
    mlx.insert(
        format!("{prefix}.scales"),
        "BF16",
        vec![rows, cols / 64],
        qs,
    );
    mlx.insert(
        format!("{prefix}.biases"),
        "BF16",
        vec![rows, cols / 64],
        qb,
    );
}

pub(super) fn add_linear_pair(
    nat: &mut StWriter,
    mlx: &mut StWriter,
    nat_p: &str,
    mlx_p: &str,
    vals: &[f32],
    rows: usize,
    cols: usize,
) {
    let vals = mlx.snap(vals.to_vec(), cols);
    nat.bf16(format!("{nat_p}.weight"), vec![rows, cols], &vals);
    add_q8_mlx(mlx, mlx_p, &vals, rows, cols);
}

fn add_experts_pair(nat: &mut StWriter, mlx: &mut StWriter, nat_p: &str, mlx_p: &str, seed: u64) {
    if let Some(q) = mlx.quant {
        quant::add_experts(nat, mlx, q, nat_p, mlx_p, seed);
        return;
    }
    let (mut all_w1, mut all_s1, mut all_w2, mut all_s2) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for e in 0..NUM_EXPERTS {
        let (w1, s1) = det_mxfp4(seed + (e as u64) * 13 + 1, EXPERT_INTER, LATENT_DIM);
        let (w2, s2) = det_mxfp4(seed + (e as u64) * 13 + 2, LATENT_DIM, EXPERT_INTER);
        nat.insert(
            format!("{nat_p}.experts.{e}.w1.weight"),
            "U8",
            vec![EXPERT_INTER, LATENT_DIM / 2],
            w1.clone(),
        );
        nat.insert(
            format!("{nat_p}.experts.{e}.w1.weight_scale"),
            "U8",
            vec![EXPERT_INTER, LATENT_DIM / 32],
            s1.clone(),
        );
        nat.insert(
            format!("{nat_p}.experts.{e}.w2.weight"),
            "U8",
            vec![LATENT_DIM, EXPERT_INTER / 2],
            w2.clone(),
        );
        nat.insert(
            format!("{nat_p}.experts.{e}.w2.weight_scale"),
            "U8",
            vec![LATENT_DIM, EXPERT_INTER / 32],
            s2.clone(),
        );
        all_w1.extend_from_slice(&w1);
        all_s1.extend_from_slice(&s1);
        all_w2.extend_from_slice(&w2);
        all_s2.extend_from_slice(&s2);
    }
    mlx.insert(
        format!("{mlx_p}.switch_mlp.w1.weight"),
        "U32",
        vec![NUM_EXPERTS, EXPERT_INTER, LATENT_DIM / 8],
        all_w1,
    );
    mlx.insert(
        format!("{mlx_p}.switch_mlp.w1.scales"),
        "U8",
        vec![NUM_EXPERTS, EXPERT_INTER, LATENT_DIM / 32],
        all_s1,
    );
    mlx.insert(
        format!("{mlx_p}.switch_mlp.w2.weight"),
        "U32",
        vec![NUM_EXPERTS, LATENT_DIM, EXPERT_INTER / 8],
        all_w2,
    );
    mlx.insert(
        format!("{mlx_p}.switch_mlp.w2.scales"),
        "U8",
        vec![NUM_EXPERTS, LATENT_DIM, EXPERT_INTER / 32],
        all_s2,
    );
}

pub(super) fn add_gdp_pair(
    nat: &mut StWriter,
    mlx: &mut StWriter,
    nat_l: &str,
    mlx_l: &str,
    seed: u64,
) {
    let (q_dim, k_dim) = (GDP_HEADS * GDP_QK_DIM, GDP_HEADS * GDP_HH * GDP_QK_DIM);
    let (v_dim, g_dim) = (GDP_HEADS * GDP_HH * GDP_V_DIM, GDP_HEADS * GDP_V_DIM);
    let wq = mlx.snap(det_vec(seed + 1, q_dim * DIM, 0.08), DIM);
    let wk = mlx.snap(det_vec(seed + 2, k_dim * DIM, 0.08), DIM);
    let wv = mlx.snap(det_vec(seed + 3, v_dim * DIM, 0.08), DIM);
    let wg = mlx.snap(det_vec(seed + 4, g_dim * DIM, 0.08), DIM);
    nat.bf16(
        format!("{nat_l}.attention.wq.weight"),
        vec![q_dim, DIM],
        &wq,
    );
    nat.bf16(
        format!("{nat_l}.attention.wk.weight"),
        vec![k_dim, DIM],
        &wk,
    );
    nat.bf16(
        format!("{nat_l}.attention.wv.weight"),
        vec![v_dim, DIM],
        &wv,
    );
    nat.bf16(
        format!("{nat_l}.attention.wo_gate.weight"),
        vec![g_dim, DIM],
        &wg,
    );
    let qkvg: Vec<f32> = [wq.as_slice(), &wk, &wv, &wg].concat();
    add_q8_mlx(
        mlx,
        &format!("{mlx_l}.self_attn.wqkv_gate"),
        &qkvg,
        q_dim + k_dim + v_dim + g_dim,
        DIM,
    );

    let wd = mlx.snap(det_vec(seed + 5, GDP_HEADS * DIM, 0.05), DIM);
    let wb = mlx.snap(det_vec(seed + 6, GDP_HEADS * GDP_HH * DIM, 0.05), DIM);
    nat.bf16(
        format!("{nat_l}.attention.w_decay.weight"),
        vec![GDP_HEADS, DIM],
        &wd,
    );
    nat.bf16(
        format!("{nat_l}.attention.w_beta.weight"),
        vec![GDP_HEADS * GDP_HH, DIM],
        &wb,
    );
    let db: Vec<f32> = [wd.as_slice(), &wb].concat();
    add_q8_mlx(
        mlx,
        &format!("{mlx_l}.self_attn.w_decay_beta"),
        &db,
        GDP_HEADS + GDP_HEADS * GDP_HH,
        DIM,
    );

    let wo = det_vec(seed + 7, DIM * g_dim, 0.08);
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.attention.wo"),
        &format!("{mlx_l}.self_attn.o_proj"),
        &wo,
        DIM,
        g_dim,
    );

    let qc = det_vec(seed + 8, q_dim * GDP_CONV_K, 0.2);
    let kc = det_vec(seed + 9, k_dim * GDP_CONV_K, 0.2);
    let vc = det_vec(seed + 10, v_dim * GDP_CONV_K, 0.2);
    nat.bf16(
        format!("{nat_l}.attention.q_conv1d.weight"),
        vec![q_dim, 1, GDP_CONV_K],
        &qc,
    );
    nat.bf16(
        format!("{nat_l}.attention.k_conv1d.weight"),
        vec![k_dim, 1, GDP_CONV_K],
        &kc,
    );
    nat.bf16(
        format!("{nat_l}.attention.v_conv1d.weight"),
        vec![v_dim, 1, GDP_CONV_K],
        &vc,
    );
    let conv_all: Vec<f32> = [qc.as_slice(), &kc, &vc].concat();
    mlx.bf16(
        format!("{mlx_l}.self_attn.conv1d.weight"),
        vec![q_dim + k_dim + v_dim, GDP_CONV_K, 1],
        &conv_all,
    );

    let a_log = det_vec(seed + 11, GDP_HEADS, 0.3);
    let dt_bias = det_vec(seed + 12, GDP_HEADS, 0.3);
    let o_norm = vec![1.0f32; g_dim];
    nat.bf16(
        format!("{nat_l}.attention.decay.A_log"),
        vec![GDP_HEADS],
        &a_log,
    );
    nat.bf16(
        format!("{nat_l}.attention.decay.dt_bias"),
        vec![GDP_HEADS],
        &dt_bias,
    );
    nat.bf16(
        format!("{nat_l}.attention.o_norm.weight"),
        vec![g_dim],
        &o_norm,
    );
    // Exercise F32 -> BF16 conversion on MLX scalar/norm tensors!
    mlx.f32(format!("{mlx_l}.self_attn.A_log"), vec![GDP_HEADS], &a_log);
    mlx.f32(
        format!("{mlx_l}.self_attn.dt_bias"),
        vec![GDP_HEADS],
        &dt_bias,
    );
    mlx.bf16(
        format!("{mlx_l}.self_attn.o_norm.weight"),
        vec![g_dim],
        &o_norm,
    );
}

pub(super) fn add_dsa_pair(
    nat: &mut StWriter,
    mlx: &mut StWriter,
    nat_l: &str,
    mlx_l: &str,
    seed: u64,
) {
    let (q_dim, kv_dim) = (N_HEADS * HEAD_DIM, N_KV_HEADS * HEAD_DIM);
    let wq = mlx.snap(det_vec(seed + 1, q_dim * DIM, 0.08), DIM);
    let wk = mlx.snap(det_vec(seed + 2, kv_dim * DIM, 0.08), DIM);
    let wv = mlx.snap(det_vec(seed + 3, kv_dim * DIM, 0.08), DIM);
    nat.bf16(
        format!("{nat_l}.attention.wq.weight"),
        vec![q_dim, DIM],
        &wq,
    );
    nat.bf16(
        format!("{nat_l}.attention.wk.weight"),
        vec![kv_dim, DIM],
        &wk,
    );
    nat.bf16(
        format!("{nat_l}.attention.wv.weight"),
        vec![kv_dim, DIM],
        &wv,
    );
    let qkv: Vec<f32> = [wq.as_slice(), &wk, &wv].concat();
    add_q8_mlx(
        mlx,
        &format!("{mlx_l}.self_attn.qkv_proj"),
        &qkv,
        q_dim + 2 * kv_dim,
        DIM,
    );

    let wo = det_vec(seed + 4, DIM * q_dim, 0.08);
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.attention.wo"),
        &format!("{mlx_l}.self_attn.o_proj"),
        &wo,
        DIM,
        q_dim,
    );

    let (qln_w, qln_b) = (vec![1.0f32; DIM], vec![0.0f32; DIM]);
    let (kln_w, kln_b) = (vec![1.0f32; DSA_IDX_DIM], vec![0.0f32; DSA_IDX_DIM]);
    for (k, v) in [
        ("q_input_norm.weight", &qln_w),
        ("q_input_norm.bias", &qln_b),
        ("k_norm.weight", &kln_w),
        ("k_norm.bias", &kln_b),
    ] {
        nat.bf16(format!("{nat_l}.attention.indexer.{k}"), vec![v.len()], v);
        mlx.bf16(format!("{mlx_l}.self_attn.indexer.{k}"), vec![v.len()], v);
    }
    let wqb = det_vec(seed + 5, DSA_IDX_HEADS * DSA_IDX_DIM * DIM, 0.08);
    let iwk = det_vec(seed + 6, DSA_IDX_DIM * DIM, 0.08);
    let iwp = det_vec(seed + 7, DSA_IDX_HEADS * DIM, 0.08);
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.attention.indexer.wq_b"),
        &format!("{mlx_l}.self_attn.indexer.wq_b"),
        &wqb,
        DSA_IDX_HEADS * DSA_IDX_DIM,
        DIM,
    );
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.attention.indexer.wk"),
        &format!("{mlx_l}.self_attn.indexer.wk"),
        &iwk,
        DSA_IDX_DIM,
        DIM,
    );
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.attention.indexer.weights_proj"),
        &format!("{mlx_l}.self_attn.indexer.weights_proj"),
        &iwp,
        DSA_IDX_HEADS,
        DIM,
    );
}

pub(super) fn add_moe_pair(
    nat: &mut StWriter,
    mlx: &mut StWriter,
    nat_l: &str,
    mlx_l: &str,
    seed: u64,
    with_shortcut_reader: bool,
) {
    if with_shortcut_reader {
        let srl = det_vec(seed + 1, NUM_RES, 0.2);
        nat.bf16(
            format!("{nat_l}.shortcut_moe_reader.read_logit"),
            vec![NUM_RES],
            &srl,
        );
        mlx.f32(
            format!("{mlx_l}.mlp.shortcut_wide_residual.read_logit"),
            vec![NUM_RES],
            &srl,
        );
    }
    let sn = vec![1.0f32; DIM];
    nat.bf16(
        format!("{nat_l}.shortcut_moe_pre_norm.weight"),
        vec![DIM],
        &sn,
    );
    mlx.bf16(format!("{mlx_l}.mlp.shortcut_norm.weight"), vec![DIM], &sn);

    let gate = det_vec(seed + 2, NUM_EXPERTS * DIM, 0.15);
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.gate"),
        &format!("{mlx_l}.mlp.gate"),
        &gate,
        NUM_EXPERTS,
        DIM,
    );
    let rbias = vec![2.0f32, 1.0, -1.0, -2.0];
    nat.f32(format!("{nat_l}.router_biases"), vec![NUM_EXPERTS], &rbias);
    mlx.f32(
        format!("{mlx_l}.mlp.router_biases"),
        vec![NUM_EXPERTS],
        &rbias,
    );

    let mdown = det_vec(seed + 4, LATENT_DIM * DIM, 0.08);
    let mup = det_vec(seed + 5, DIM * LATENT_DIM, 0.08);
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.routed_expert_down_proj"),
        &format!("{mlx_l}.mlp.routed_expert_down_proj"),
        &mdown,
        LATENT_DIM,
        DIM,
    );
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.routed_expert_up_proj"),
        &format!("{mlx_l}.mlp.routed_expert_up_proj"),
        &mup,
        DIM,
        LATENT_DIM,
    );

    let lnorm = vec![1.0f32; LATENT_DIM];
    nat.bf16(
        format!("{nat_l}.routed_expert_norm.weight"),
        vec![LATENT_DIM],
        &lnorm,
    );
    mlx.bf16(
        format!("{mlx_l}.mlp.routed_expert_norm.weight"),
        vec![LATENT_DIM],
        &lnorm,
    );

    let sw1 = det_vec(seed + 6, EXPERT_INTER * DIM, 0.08);
    let sw2 = det_vec(seed + 7, DIM * EXPERT_INTER, 0.08);
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.shared_experts.w1"),
        &format!("{mlx_l}.mlp.shared_experts.w1"),
        &sw1,
        EXPERT_INTER,
        DIM,
    );
    add_linear_pair(
        nat,
        mlx,
        &format!("{nat_l}.shared_experts.w2"),
        &format!("{mlx_l}.mlp.shared_experts.w2"),
        &sw2,
        DIM,
        EXPERT_INTER,
    );
    add_experts_pair(nat, mlx, nat_l, &format!("{mlx_l}.mlp"), seed + 100);
}

pub(super) fn add_wide_logits(
    nat: &mut StWriter,
    mlx: &mut StWriter,
    nat_conn: &str,
    mlx_conn: &str,
    seed: u64,
) {
    let r = det_vec(seed + 1, NUM_RES, 0.25);
    let w = det_vec(seed + 2, NUM_RES, 0.25);
    let ret = det_vec(seed + 3, NUM_RES, 0.25);
    nat.bf16(format!("{nat_conn}.reader.read_logit"), vec![NUM_RES], &r);
    nat.bf16(format!("{nat_conn}.writer.write_logit"), vec![NUM_RES], &w);
    nat.bf16(
        format!("{nat_conn}.writer.discount.retention_logit"),
        vec![NUM_RES],
        &ret,
    );
    mlx.f32(format!("{mlx_conn}.read_logit"), vec![NUM_RES], &r);
    mlx.f32(format!("{mlx_conn}.write_logit"), vec![NUM_RES], &w);
    mlx.f32(format!("{mlx_conn}.retention_logit"), vec![NUM_RES], &ret);
}
