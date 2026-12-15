#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

//! Minimal §11.1-valid FITQ v1.0 container builder and CPU reference helpers for oracle tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_models::ModelError;
use oxil_models::fitq::sha256::Sha256;
use oxil_models::fitq::{TrellisCode, row_words};
use serde_json::{Map, Value, json};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let seq = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "oxil_fitq_oracle_{tag}_{}_{nanos}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub struct Rng(u64);

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16
}

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed() - 127 + 15;
    let mant = (bits >> 13) & 0x03FF;
    if exp <= 0 {
        return sign | 1u16;
    }
    if exp >= 31 {
        return sign | 0x7BFF;
    }
    sign | ((exp as u16) << 10) | (mant as u16)
}

fn mask_sign_tail(words: &mut [u32], n: usize) {
    let rem = n % 32;
    if rem != 0
        && let Some(last) = words.last_mut()
    {
        *last &= (1u32 << rem) - 1;
    }
}

fn mask_ring_tail_word(words: &mut [u32], n_vals: usize, code: TrellisCode) {
    let n_steps = n_vals / 4;
    let b_c = if code.is_split() {
        n_steps * code.coarse_step_bits()
    } else {
        n_steps * code.step_bits()
    };
    let w_c = b_c.div_ceil(32);
    let pad_bits = w_c * 32 - b_c;
    if pad_bits > 0
        && let Some(last) = words.get_mut(w_c - 1)
    {
        *last &= !((1u32 << pad_bits) - 1);
    }
}

struct Pending {
    meta: Map<String, Value>,
    parts: BTreeMap<String, Vec<u8>>,
}

pub struct MiniFitq {
    records: BTreeMap<String, Pending>,
}

impl MiniFitq {
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
        }
    }

    fn insert(&mut self, name: &str, meta: Value, parts: BTreeMap<String, Vec<u8>>) {
        let map = match meta {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        self.records
            .insert(name.to_owned(), Pending { meta: map, parts });
    }

    pub fn push_exact_raw(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        data: Vec<u8>,
        layer: i64,
        role: &str,
    ) {
        self.insert(
            name,
            json!({
                "dtype": dtype,
                "kind": "exact",
                "layer": layer,
                "role": role,
                "shape": shape
            }),
            BTreeMap::from([("data".to_owned(), data)]),
        );
    }

    pub fn push_exact_bf16(
        &mut self,
        name: &str,
        shape: &[usize],
        vals: &[f32],
        layer: i64,
        role: &str,
    ) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        self.push_exact_raw(name, "BF16", shape, bytes, layer, role);
    }

    pub fn push_signs(&mut self, name: &str, n: usize, block: usize, rng: &mut Rng) {
        let mut words: Vec<u32> = (0..n.div_ceil(32)).map(|_| rng.next_u32()).collect();
        mask_sign_tail(&mut words, n);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.insert(
            name,
            json!({
                "block": block,
                "kind": "signs",
                "layer": -1,
                "n": n,
                "role": "sign",
                "shape": [n]
            }),
            BTreeMap::from([("bits".to_owned(), bytes)]),
        );
    }

    pub fn push_packed(
        &mut self,
        name: &str,
        code: TrellisCode,
        n: usize,
        k: usize,
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<&str>,
        layer: i64,
        role: &str,
        rng: &mut Rng,
    ) {
        let n_words = (n / 16) * (k / 16) * code.tile_words();
        let streams: Vec<u8> = (0..n_words)
            .flat_map(|_| rng.next_u32().to_le_bytes())
            .collect();
        let s_row: Vec<u8> = (0..n)
            .flat_map(|_| f32_to_f16_bits(0.05 + 0.05 * rng.next_f32().abs()).to_le_bytes())
            .collect();
        let mut parts =
            BTreeMap::from([("s_row".to_owned(), s_row), ("streams".to_owned(), streams)]);
        if rot_out > 1 {
            let mut os: Vec<u32> = (0..n.div_ceil(32)).map(|_| rng.next_u32()).collect();
            mask_sign_tail(&mut os, n);
            parts.insert(
                "out_signs".to_owned(),
                os.iter().flat_map(|w| w.to_le_bytes()).collect(),
            );
        }
        let sign_v = sign_in.map_or(Value::Null, |s| Value::String(s.to_owned()));
        self.insert(
            name,
            json!({
                "L": code.window_bits(),
                "V": 4,
                "centre": code.centre(),
                "code": code.as_str(),
                "effort": "default",
                "kS": code.step_bits(),
                "kind": "packed",
                "layer": layer,
                "role": role,
                "rot_in": rot_in,
                "rot_out": rot_out,
                "shape": [n, k],
                "sign_in": sign_v,
                "unit": code.default_unit(),
            }),
            parts,
        );
    }

    pub fn push_plain8(
        &mut self,
        name: &str,
        n: usize,
        k: usize,
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<&str>,
        layer: i64,
        role: &str,
        rng: &mut Rng,
    ) {
        let u8s: Vec<u8> = (0..n * k)
            .map(|_| (128i32 + ((rng.next_u32() % 41).cast_signed() - 20)) as u8)
            .collect();
        let s_row: Vec<u8> = (0..n)
            .flat_map(|_| f32_to_f16_bits(0.01 + 0.01 * rng.next_f32().abs()).to_le_bytes())
            .collect();
        let mut parts = BTreeMap::from([("s_row".to_owned(), s_row), ("u8".to_owned(), u8s)]);
        if rot_out > 1 {
            let mut os: Vec<u32> = (0..n.div_ceil(32)).map(|_| rng.next_u32()).collect();
            mask_sign_tail(&mut os, n);
            parts.insert(
                "out_signs".to_owned(),
                os.iter().flat_map(|w| w.to_le_bytes()).collect(),
            );
        }
        let sign_v = sign_in.map_or(Value::Null, |s| Value::String(s.to_owned()));
        self.insert(
            name,
            json!({
                "kind": "plain8",
                "layer": layer,
                "role": role,
                "rot_in": rot_in,
                "rot_out": rot_out,
                "shape": [n, k],
                "sign_in": sign_v,
            }),
            parts,
        );
    }

    pub fn push_int8row_with_scales(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        scale_bits: &[u16],
        layer: i64,
        role: &str,
        rng: &mut Rng,
    ) {
        let u8s: Vec<u8> = (0..rows * cols)
            .map(|_| (128i32 + ((rng.next_u32() % 41).cast_signed() - 20)) as u8)
            .collect();
        let scale: Vec<u8> = scale_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        self.insert(
            name,
            json!({
                "kind": "int8row",
                "layer": layer,
                "role": role,
                "shape": [rows, cols]
            }),
            BTreeMap::from([("scale".to_owned(), scale), ("u8".to_owned(), u8s)]),
        );
    }

    pub fn push_int8row(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        layer: i64,
        role: &str,
        rng: &mut Rng,
    ) {
        let scales: Vec<u16> = (0..rows)
            .map(|_| f32_to_f16_bits(0.01 + 0.01 * rng.next_f32().abs()))
            .collect();
        self.push_int8row_with_scales(name, rows, cols, &scales, layer, role, rng);
    }

    pub fn push_packedrow(
        &mut self,
        name: &str,
        code: TrellisCode,
        unit: f32,
        rows: usize,
        cols: usize,
        layer: i64,
        role: &str,
        rng: &mut Rng,
    ) -> Result<(), ModelError> {
        let rw = row_words(cols, code)?;
        let full_rings = cols / 256;
        let rem = cols % 256;
        let mut streams = Vec::with_capacity(rows * rw * 4);
        for _ in 0..rows {
            let mut row = vec![0u32; rw];
            for w in &mut row {
                *w = rng.next_u32();
            }
            if rem > 0 {
                let tail_off = full_rings * code.tile_words();
                mask_ring_tail_word(&mut row[tail_off..], rem, code);
            }
            for w in row {
                streams.extend_from_slice(&w.to_le_bytes());
            }
        }
        let scale: Vec<u8> = (0..rows)
            .flat_map(|_| f32_to_f16_bits(0.02 + 0.02 * rng.next_f32().abs()).to_le_bytes())
            .collect();
        self.insert(
            name,
            json!({
                "L": code.window_bits(),
                "V": 4,
                "centre": code.centre(),
                "code": code.as_str(),
                "effort": "default",
                "kS": code.step_bits(),
                "kind": "packedrow",
                "layer": layer,
                "role": role,
                "shape": [rows, cols],
                "unit": unit,
            }),
            BTreeMap::from([("scale".to_owned(), scale), ("streams".to_owned(), streams)]),
        );
        Ok(())
    }

    pub fn write_to(&self, path: &Path, names: &Value) -> Result<(), Box<dyn std::error::Error>> {
        let mut payload = Vec::<u8>::new();
        let mut tensors_obj = Map::new();
        let mut tensor_sha_obj = Map::new();
        for (name, rec) in &self.records {
            let mut parts_obj = Map::new();
            let mut th = Sha256::new();
            for (pname, data) in &rec.parts {
                let rem = payload.len() % 64;
                if rem != 0 {
                    payload.resize(payload.len() + (64 - rem), 0u8);
                }
                let off = payload.len();
                payload.extend_from_slice(data);
                th.update(data);
                parts_obj.insert(pname.clone(), json!([off, data.len()]));
            }
            tensor_sha_obj.insert(name.clone(), json!(th.finalize_hex()));
            let mut meta = rec.meta.clone();
            meta.insert("parts".to_owned(), Value::Object(parts_obj));
            tensors_obj.insert(name.clone(), Value::Object(meta));
        }
        let ts_json = serde_json::to_vec(&Value::Object(tensor_sha_obj.clone()))?;
        let t_json = serde_json::to_vec(&Value::Object(tensors_obj.clone()))?;
        let mut wh = Sha256::new();
        wh.update(b"{\"tensor_sha256\":");
        wh.update(&ts_json);
        wh.update(b",\"tensors\":");
        wh.update(&t_json);
        wh.update(b"}");
        let weights_sha = wh.finalize_hex();

        let zero_sig = "0".repeat(64);
        let build_root = |sig: &str| -> Value {
            json!({
                "format": "FITQ",
                "meta": {
                    "names": names,
                    "signature": sig,
                    "snapshot": "1.0",
                    "tensor_sha256": tensor_sha_obj,
                    "weights_sha256": weights_sha,
                },
                "tensors": tensors_obj,
                "version": 1
            })
        };
        let zero_text = serde_json::to_vec(&build_root(&zero_sig))?;
        let mut sh = Sha256::new();
        sh.update(&zero_text);
        let signature = sh.finalize_hex();
        let mut header_bytes = serde_json::to_vec(&build_root(&signature))?;
        let padded_h = ((16 + header_bytes.len()).div_ceil(64) * 64) - 16;
        header_bytes.resize(padded_h, b' ');

        let mut out = Vec::with_capacity(16 + header_bytes.len() + payload.len());
        out.extend_from_slice(b"FITQ");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, out)?;
        Ok(())
    }
}

pub fn default_names() -> Value {
    json!({
        "embedding": "embed.weight",
        "experts": "experts",
        "head": "head.weight",
        "layers": "layers.",
    })
}

pub fn cpu_matmul_nt(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += f64::from(x[r * k + j]) * f64::from(w[c * k + j]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

pub fn rel_l2_and_max(a: &[f32], b: &[f32]) -> (f32, f32) {
    let (mut num, mut den, mut max_abs) = (0.0_f64, 0.0_f64, 0.0_f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        max_abs = max_abs.max(d.abs());
        num += f64::from(d) * f64::from(d);
        den += f64::from(y) * f64::from(y);
    }
    ((num / den.max(1e-12)).sqrt() as f32, max_abs)
}

/// Builds a 1-layer `.fitq` checkpoint with root-level `meta.names` (`layers.`, `embed_tokens.weight`)
/// and a bare PLE shard name without `.weight` suffix.
pub fn build_root_bare_ple_fixture(
    root_dir: &Path,
    rng: &mut Rng,
) -> Result<(), Box<dyn std::error::Error>> {
    let (h, hc, lr, vocab, ne, ni, ns) = (64usize, 2, 32, 32, 2, 32, 32);
    let mut rfb = MiniFitq::new();
    rfb.push_int8row("embed_tokens.weight", vocab, h, -1, "embed", rng);
    rfb.push_plain8("lm_head.weight", vocab, h, 1, 1, None, -1, "head", rng);
    for (pfx, layer, use_combine) in [
        ("hyper_connection_mixer", -1i64, false),
        ("layers.0.attn_hyper_connection", 0, true),
        ("layers.0.mlp_hyper_connection", 0, true),
    ] {
        rfb.push_exact_bf16(
            &format!("{pfx}.hc_norm.weight"),
            &[hc * h],
            &vec![0.05; hc * h],
            layer,
            "norm",
        );
        rfb.push_plain8(
            &format!("{pfx}.input_mix_weight_down.weight"),
            lr,
            hc * h,
            1,
            1,
            None,
            layer,
            "linear",
            rng,
        );
        rfb.push_plain8(
            &format!("{pfx}.input_mix_weight_up.weight"),
            hc * h,
            lr,
            1,
            1,
            None,
            layer,
            "linear",
            rng,
        );
        if use_combine {
            rfb.push_exact_bf16(
                &format!("{pfx}.block_inject_weight.weight"),
                &[hc, hc * h],
                &vec![0.05; hc * hc * h],
                layer,
                "linear",
            );
        }
    }
    let ple_p = "layers.0.ple";
    let emb_p = "layers.0.ple.ple_embedding";
    rfb.push_exact_raw(
        &format!("{emb_p}.layer_multipliers"),
        "I64",
        &[3],
        [23_703_573i64, 20_109_073, 8_052_911]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect(),
        0,
        "table_const",
    );
    rfb.push_exact_raw(
        &format!("{emb_p}.ngram_heads_vocab_sizes"),
        "I64",
        &[2],
        [13i64, 17].into_iter().flat_map(i64::to_le_bytes).collect(),
        0,
        "table_const",
    );
    rfb.push_exact_raw(
        &format!("{emb_p}.ngram_heads_offsets"),
        "I64",
        &[2],
        [0i64, 13].into_iter().flat_map(i64::to_le_bytes).collect(),
        0,
        "table_const",
    );
    rfb.push_int8row(
        &format!("{emb_p}.ngram_embedding.shard_0"),
        32,
        16,
        0,
        "table",
        rng,
    );
    rfb.push_plain8(
        &format!("{ple_p}.key_proj.weight"),
        hc * h,
        32,
        1,
        1,
        None,
        0,
        "ple",
        rng,
    );
    rfb.push_plain8(
        &format!("{ple_p}.value_proj.weight"),
        h,
        32,
        1,
        1,
        None,
        0,
        "ple",
        rng,
    );
    rfb.push_exact_bf16(
        &format!("{ple_p}.conv1d.weight"),
        &[hc * h, 1, 2],
        &vec![0.05; hc * h * 2],
        0,
        "conv",
    );
    rfb.push_exact_bf16(
        &format!("{ple_p}.norm_key.weight"),
        &[hc * h],
        &vec![0.05; hc * h],
        0,
        "norm",
    );
    rfb.push_exact_bf16(
        &format!("{ple_p}.norm_query.weight"),
        &[hc * h],
        &vec![0.05; hc * h],
        0,
        "norm",
    );
    rfb.push_exact_bf16(
        &format!("{ple_p}.norm_conv.weight"),
        &[hc * h],
        &vec![0.05; hc * h],
        0,
        "norm",
    );
    rfb.push_plain8(
        "layers.0.linear_attn.in_proj_qkv.weight",
        96,
        h,
        1,
        1,
        None,
        0,
        "gdn",
        rng,
    );
    rfb.push_plain8(
        "layers.0.linear_attn.in_proj_z.weight",
        32,
        h,
        1,
        1,
        None,
        0,
        "gdn",
        rng,
    );
    rfb.push_exact_bf16(
        "layers.0.linear_attn.in_proj_a.weight",
        &[1, h],
        &vec![0.01; h],
        0,
        "gdn",
    );
    rfb.push_exact_bf16(
        "layers.0.linear_attn.in_proj_b.weight",
        &[1, h],
        &vec![0.01; h],
        0,
        "gdn",
    );
    rfb.push_exact_bf16(
        "layers.0.linear_attn.conv1d.weight",
        &[96, 1, 4],
        &vec![0.05; 96 * 4],
        0,
        "conv",
    );
    rfb.push_exact_bf16("layers.0.linear_attn.A_log", &[1], &[-1.0], 0, "gdn");
    rfb.push_exact_bf16("layers.0.linear_attn.dt_bias", &[1], &[0.1], 0, "gdn");
    rfb.push_exact_bf16(
        "layers.0.linear_attn.norm.weight",
        &[32],
        &[1.0; 32],
        0,
        "norm",
    );
    rfb.push_plain8(
        "layers.0.linear_attn.out_proj.weight",
        h,
        32,
        1,
        1,
        None,
        0,
        "gdn",
        rng,
    );
    rfb.push_exact_bf16(
        "layers.0.mlp.gate.weight",
        &[ne, h],
        &vec![0.05; ne * h],
        0,
        "router",
    );
    rfb.push_exact_bf16(
        "layers.0.mlp.shared_expert_gate.weight",
        &[1, h],
        &vec![0.05; h],
        0,
        "router",
    );
    rfb.push_plain8(
        "layers.0.mlp.shared_expert.gate_proj.weight",
        ns,
        h,
        1,
        1,
        None,
        0,
        "mlp_gate",
        rng,
    );
    rfb.push_plain8(
        "layers.0.mlp.shared_expert.up_proj.weight",
        ns,
        h,
        1,
        1,
        None,
        0,
        "mlp_up",
        rng,
    );
    rfb.push_plain8(
        "layers.0.mlp.shared_expert.down_proj.weight",
        h,
        ns,
        1,
        1,
        None,
        0,
        "mlp_down",
        rng,
    );
    for e in 0..ne {
        rfb.push_packed(
            &format!("layers.0.mlp.experts.{e}.gate_up"),
            TrellisCode::T4,
            2 * ni,
            h,
            1,
            1,
            None,
            0,
            "mlp_gate_up",
            rng,
        );
        rfb.push_packed(
            &format!("layers.0.mlp.experts.{e}.down"),
            TrellisCode::T4,
            h,
            ni,
            1,
            1,
            None,
            0,
            "mlp_down",
            rng,
        );
    }

    let cfg_json = json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": h, "num_hidden_layers": 1, "layer_types": ["linear_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "partial_rotary_factor": 0.25, "num_experts": ne, "num_experts_per_tok": 1,
            "hc_count": hc, "hc_low_rank": lr, "hc_use_dynamic": true, "hc_use_post_norm": true,
            "indexer_budget": 16, "max_position_embeddings": 128,
            "ple_layer_ids": [1], "ple_embed_dim": 32, "ple_conv_kernel_size": 2,
            "ngram_size": 3, "heads_per_ngram": 1,
            "split_ngram_parts": 1, "linear_num_key_heads": 1, "linear_num_value_heads": 1,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
            "vocab_size": vocab, "eos_token_id": 0
        }
    });
    fs::write(
        root_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg_json)?,
    )?;
    rfb.write_to(
        &root_dir.join("model.fitq"),
        &json!({ "embedding": "embed_tokens.weight", "experts": "mlp.experts", "head": "lm_head.weight", "layers": "layers." }),
    )
}
