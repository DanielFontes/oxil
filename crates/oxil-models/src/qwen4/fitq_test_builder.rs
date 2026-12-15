#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

//! Spec-compliant FITQ v1.0 single-file `.fitq` builder for end-to-end `Qwen4MoeModel` Metal tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::fitq::TrellisCode;
use crate::fitq::code::ring_word_counts;
use crate::fitq::row_words;
use crate::fitq::sha256::{Sha256, hex_lower};

pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(super) fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    pub(super) fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16
}

fn f32_to_f16_bits(v: f32) -> u16 {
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

pub(super) fn rand_vec(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32() * scale).collect()
}

fn mask_sign_tail(words: &mut [u32], n: usize) {
    let rem = n % 32;
    if rem != 0
        && let Some(last) = words.last_mut()
    {
        *last &= (1u32 << rem) - 1;
    }
}

struct PendingRecord {
    meta: Map<String, Value>,
    parts: BTreeMap<String, Vec<u8>>,
}

pub(super) struct FitqBuilder {
    records: BTreeMap<String, PendingRecord>,
}

impl FitqBuilder {
    pub(super) fn new() -> Self {
        Self {
            records: BTreeMap::new(),
        }
    }

    fn insert_json(
        &mut self,
        name: impl Into<String>,
        meta: Value,
        parts: BTreeMap<String, Vec<u8>>,
    ) {
        let map = match meta {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        self.records
            .insert(name.into(), PendingRecord { meta: map, parts });
    }

    pub(super) fn push_exact_bf16(
        &mut self,
        name: &str,
        layer: i64,
        role: &str,
        shape: &[usize],
        vals: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        self.insert_json(
            name,
            json!({ "dtype": "BF16", "kind": "exact", "layer": layer, "role": role, "shape": shape }),
            BTreeMap::from([("data".into(), bytes)]),
        );
    }

    pub(super) fn push_exact_i64(
        &mut self,
        name: &str,
        layer: i64,
        role: &str,
        shape: &[usize],
        vals: &[i64],
    ) {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.insert_json(
            name,
            json!({ "dtype": "I64", "kind": "exact", "layer": layer, "role": role, "shape": shape }),
            BTreeMap::from([("data".into(), bytes)]),
        );
    }

    pub(super) fn push_signs(
        &mut self,
        name: &str,
        layer: i64,
        n: usize,
        block: usize,
        rng: &mut Rng,
    ) {
        let mut words: Vec<u32> = (0..n.div_ceil(32)).map(|_| rng.next_u32()).collect();
        mask_sign_tail(&mut words, n);
        let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        self.insert_json(
            name,
            json!({ "block": block, "kind": "signs", "layer": layer, "n": n, "role": "signs", "shape": [n] }),
            BTreeMap::from([("bits".into(), bytes)]),
        );
    }

    pub(super) fn push_packed(
        &mut self,
        name: &str,
        layer: i64,
        role: &str,
        code: TrellisCode,
        n_rows: usize,
        k_cols: usize,
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<&str>,
        rng: &mut Rng,
    ) {
        let n_tiles = (n_rows / 16) * (k_cols / 16);
        let streams: Vec<u8> = (0..n_tiles * code.tile_words())
            .flat_map(|_| rng.next_u32().to_le_bytes())
            .collect();
        let s_row: Vec<u8> = (0..n_rows)
            .flat_map(|_| f32_to_f16_bits(0.004 + 0.004 * rng.next_f32().abs()).to_le_bytes())
            .collect();
        let mut parts = BTreeMap::from([("s_row".into(), s_row), ("streams".into(), streams)]);
        if rot_out > 1 {
            let mut os: Vec<u32> = (0..n_rows.div_ceil(32)).map(|_| rng.next_u32()).collect();
            mask_sign_tail(&mut os, n_rows);
            parts.insert(
                "out_signs".into(),
                os.into_iter().flat_map(u32::to_le_bytes).collect(),
            );
        }
        self.insert_json(
            name,
            json!({
                "L": code.window_bits(), "V": 4, "centre": f64::from(code.centre()),
                "code": code.as_str(), "effort": "1", "kS": code.step_bits(), "kind": "packed",
                "layer": layer, "role": role, "rot_in": rot_in, "rot_out": rot_out,
                "shape": [n_rows, k_cols], "sign_in": sign_in, "unit": f64::from(code.default_unit()),
            }),
            parts,
        );
    }

    pub(super) fn push_plain8(
        &mut self,
        name: &str,
        layer: i64,
        role: &str,
        n_rows: usize,
        k_cols: usize,
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<&str>,
        rng: &mut Rng,
    ) {
        let u8_data: Vec<u8> = (0..n_rows * k_cols)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let s_row: Vec<u8> = (0..n_rows)
            .flat_map(|_| f32_to_f16_bits(0.0004 + 0.0004 * rng.next_f32().abs()).to_le_bytes())
            .collect();
        let mut parts = BTreeMap::from([("s_row".into(), s_row), ("u8".into(), u8_data)]);
        if rot_out > 1 {
            let mut os: Vec<u32> = (0..n_rows.div_ceil(32)).map(|_| rng.next_u32()).collect();
            mask_sign_tail(&mut os, n_rows);
            parts.insert(
                "out_signs".into(),
                os.into_iter().flat_map(u32::to_le_bytes).collect(),
            );
        }
        self.insert_json(
            name,
            json!({
                "kind": "plain8", "layer": layer, "role": role, "rot_in": rot_in,
                "rot_out": rot_out, "shape": [n_rows, k_cols], "sign_in": sign_in,
            }),
            parts,
        );
    }

    pub(super) fn push_int8row(
        &mut self,
        name: &str,
        layer: i64,
        role: &str,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
    ) {
        let u8_data: Vec<u8> = (0..rows * cols)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let scale: Vec<u8> = (0..rows)
            .flat_map(|_| f32_to_f16_bits(0.001 + 0.001 * rng.next_f32().abs()).to_le_bytes())
            .collect();
        self.insert_json(
            name,
            json!({ "kind": "int8row", "layer": layer, "role": role, "shape": [rows, cols] }),
            BTreeMap::from([("scale".into(), scale), ("u8".into(), u8_data)]),
        );
    }

    pub(super) fn push_packedrow(
        &mut self,
        name: &str,
        layer: i64,
        role: &str,
        code: TrellisCode,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rw = row_words(cols, code)?;
        let (full, rem) = (cols / 256, cols % 256);
        let mut streams = Vec::with_capacity(rows * rw * 4);
        for _ in 0..rows {
            let mut row_w: Vec<u32> = (0..rw).map(|_| rng.next_u32()).collect();
            if rem > 0 {
                let (_, w_c, _) = ring_word_counts(rem, code)?;
                let pad_bits = w_c * 32 - (rem / 4) * code.coarse_step_bits();
                if pad_bits > 0 {
                    row_w[full * code.tile_words() + w_c - 1] &= !((1u32 << pad_bits) - 1);
                }
            }
            for w in row_w {
                streams.extend_from_slice(&w.to_le_bytes());
            }
        }
        let scale: Vec<u8> = (0..rows)
            .flat_map(|_| f32_to_f16_bits(0.005 + 0.005 * rng.next_f32().abs()).to_le_bytes())
            .collect();
        self.insert_json(
            name,
            json!({
                "L": code.window_bits(), "V": 4, "centre": f64::from(code.centre()),
                "code": code.as_str(), "effort": "1", "kS": code.step_bits(), "kind": "packedrow",
                "layer": layer, "role": role, "shape": [rows, cols], "unit": f64::from(code.default_unit()),
            }),
            BTreeMap::from([("scale".into(), scale), ("streams".into(), streams)]),
        );
        Ok(())
    }

    pub(super) fn write_to(
        &self,
        path: &Path,
        names: &Value,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut payload = Vec::new();
        let mut tensors_obj = Map::new();
        let mut tensor_sha_obj = Map::new();

        for (tname, rec) in &self.records {
            let mut parts_obj = Map::new();
            let mut th = Sha256::new();
            for (pname, pbytes) in &rec.parts {
                while !payload.len().is_multiple_of(64) {
                    payload.push(0);
                }
                let off = payload.len();
                payload.extend_from_slice(pbytes);
                th.update(pbytes);
                parts_obj.insert(pname.clone(), json!([off, pbytes.len()]));
            }
            tensor_sha_obj.insert(tname.clone(), json!(hex_lower(&th.finalize())));
            let mut full_rec = rec.meta.clone();
            full_rec.insert("parts".into(), Value::Object(parts_obj));
            tensors_obj.insert(tname.clone(), Value::Object(full_rec));
        }

        let ts_json = serde_json::to_vec(&Value::Object(tensor_sha_obj.clone()))?;
        let t_json = serde_json::to_vec(&Value::Object(tensors_obj.clone()))?;
        let mut wh = Sha256::new();
        wh.update(b"{\"tensor_sha256\":");
        wh.update(&ts_json);
        wh.update(b",\"tensors\":");
        wh.update(&t_json);
        wh.update(b"}");
        let weights_sha = hex_lower(&wh.finalize());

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
        let sig = hex_lower(&sh.finalize());
        let mut hdr_bytes = serde_json::to_vec(&build_root(&sig))?;
        while !(16 + hdr_bytes.len()).is_multiple_of(64) {
            hdr_bytes.push(b' ');
        }

        let mut file_bytes = Vec::with_capacity(16 + hdr_bytes.len() + payload.len());
        file_bytes.extend_from_slice(b"FITQ");
        file_bytes.extend_from_slice(&1u32.to_le_bytes());
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&payload);
        fs::write(path, file_bytes)?;
        Ok(())
    }
}

pub(super) fn push_hc(
    fb: &mut FitqBuilder,
    rng: &mut Rng,
    prefix: &str,
    layer: i64,
    tag: &str,
    hc: usize,
    h: usize,
    lr: usize,
    use_combine: bool,
    trellis_code: Option<TrellisCode>,
) {
    fb.push_exact_bf16(
        &format!("{prefix}.hc_norm.weight"),
        layer,
        "norm",
        &[hc * h],
        &rand_vec(rng, hc * h, 0.05),
    );
    let sn_dn = format!("{tag}.in.hc_down");
    let sn_up = format!("{tag}.in.hc_up");
    fb.push_signs(&sn_dn, layer, hc * h, hc * h, rng);
    fb.push_signs(&sn_up, layer, lr, lr, rng);
    if let Some(code) = trellis_code {
        fb.push_packed(
            &format!("{prefix}.input_mix_weight_down.weight"),
            layer,
            "linear",
            code,
            lr,
            hc * h,
            hc * h,
            128,
            Some(&sn_dn),
            rng,
        );
        fb.push_packed(
            &format!("{prefix}.input_mix_weight_up.weight"),
            layer,
            "linear",
            code,
            hc * h,
            lr,
            lr,
            128,
            Some(&sn_up),
            rng,
        );
    } else {
        fb.push_plain8(
            &format!("{prefix}.input_mix_weight_down.weight"),
            layer,
            "linear",
            lr,
            hc * h,
            hc * h,
            128,
            Some(&sn_dn),
            rng,
        );
        fb.push_plain8(
            &format!("{prefix}.input_mix_weight_up.weight"),
            layer,
            "linear",
            hc * h,
            lr,
            lr,
            128,
            Some(&sn_up),
            rng,
        );
    }
    if use_combine {
        fb.push_exact_bf16(
            &format!("{prefix}.block_inject_weight.weight"),
            layer,
            "linear",
            &[hc, hc * h],
            &rand_vec(rng, hc * hc * h, 0.05),
        );
    }
}

pub(super) fn push_fitq_moe(
    fb: &mut FitqBuilder,
    rng: &mut Rng,
    prefix: &str,
    layer: i64,
    tag: &str,
    h: usize,
    ne: usize,
    ni: usize,
    ns: usize,
    gu_codes: &[TrellisCode],
    dn_codes: &[TrellisCode],
    dn_rot_out: usize,
    shared_trellis: Option<TrellisCode>,
) {
    fb.push_exact_bf16(
        &format!("{prefix}.gate.weight"),
        layer,
        "router",
        &[ne, h],
        &rand_vec(rng, ne * h, 0.1),
    );
    let gu_sign = format!("{tag}.in.experts.gate_up");
    fb.push_signs(&gu_sign, layer, h, h, rng);
    for e in 0..ne {
        fb.push_packed(
            &format!("{prefix}.experts.{e}.gate_up"),
            layer,
            "experts",
            gu_codes[e],
            2 * ni,
            h,
            h,
            128,
            Some(&gu_sign),
            rng,
        );
        let dn_sign = format!("{tag}.in.experts.{e}.down");
        fb.push_signs(&dn_sign, layer, ni, ni, rng);
        fb.push_packed(
            &format!("{prefix}.experts.{e}.down"),
            layer,
            "experts",
            dn_codes[e],
            h,
            ni,
            ni,
            dn_rot_out,
            Some(&dn_sign),
            rng,
        );
    }
    if let Some(code) = shared_trellis {
        fb.push_packed(
            &format!("{prefix}.shared_expert.gate_proj.weight"),
            layer,
            "shared_expert",
            code,
            ns,
            h,
            h,
            128,
            Some(&gu_sign),
            rng,
        );
        fb.push_packed(
            &format!("{prefix}.shared_expert.up_proj.weight"),
            layer,
            "shared_expert",
            code,
            ns,
            h,
            h,
            128,
            Some(&gu_sign),
            rng,
        );
        let sdn_sign = format!("{tag}.in.shared_down");
        fb.push_signs(&sdn_sign, layer, ns, ns, rng);
        fb.push_packed(
            &format!("{prefix}.shared_expert.down_proj.weight"),
            layer,
            "shared_expert",
            code,
            h,
            ns,
            ns,
            128,
            Some(&sdn_sign),
            rng,
        );
    } else {
        fb.push_exact_bf16(
            &format!("{prefix}.shared_expert.gate_proj.weight"),
            layer,
            "shared_expert",
            &[ns, h],
            &rand_vec(rng, ns * h, 0.04),
        );
        fb.push_exact_bf16(
            &format!("{prefix}.shared_expert.up_proj.weight"),
            layer,
            "shared_expert",
            &[ns, h],
            &rand_vec(rng, ns * h, 0.04),
        );
        fb.push_exact_bf16(
            &format!("{prefix}.shared_expert.down_proj.weight"),
            layer,
            "shared_expert",
            &[h, ns],
            &rand_vec(rng, h * ns, 0.04),
        );
    }
    fb.push_exact_bf16(
        &format!("{prefix}.shared_expert_gate.weight"),
        layer,
        "shared_expert",
        &[1, h],
        &rand_vec(rng, h, 0.05),
    );
}

pub(super) fn push_full_attn(
    fb: &mut FitqBuilder,
    rng: &mut Rng,
    prefix: &str,
    layer: i64,
    tag: &str,
    h: usize,
    fused_all_trellis: Option<TrellisCode>,
) {
    let q_sign = format!("{tag}.in.self_attn.qkv");
    fb.push_signs(&q_sign, layer, h, h, rng);
    let o_sign = format!("{tag}.in.self_attn.o");
    fb.push_signs(&o_sign, layer, 2048, 2048, rng);
    if let Some(code) = fused_all_trellis {
        fb.push_packed(
            &format!("{prefix}.q_proj.weight"),
            layer,
            "attn",
            code,
            4096,
            h,
            h,
            128,
            Some(&q_sign),
            rng,
        );
        fb.push_packed(
            &format!("{prefix}.k_proj.weight"),
            layer,
            "attn",
            code,
            256,
            h,
            h,
            128,
            Some(&q_sign),
            rng,
        );
        fb.push_packed(
            &format!("{prefix}.v_proj.weight"),
            layer,
            "attn",
            code,
            256,
            h,
            h,
            128,
            Some(&q_sign),
            rng,
        );
        fb.push_packed(
            &format!("{prefix}.indexer.index_qk_proj.weight"),
            layer,
            "attn",
            code,
            384,
            h,
            h,
            128,
            Some(&q_sign),
            rng,
        );
        fb.push_packed(
            &format!("{prefix}.o_proj.weight"),
            layer,
            "attn",
            code,
            h,
            2048,
            2048,
            128,
            Some(&o_sign),
            rng,
        );
    } else {
        fb.push_packed(
            &format!("{prefix}.q_proj.weight"),
            layer,
            "attn",
            TrellisCode::T6,
            4096,
            h,
            h,
            128,
            Some(&q_sign),
            rng,
        );
        fb.push_exact_bf16(
            &format!("{prefix}.k_proj.weight"),
            layer,
            "attn",
            &[256, h],
            &rand_vec(rng, 256 * h, 0.03),
        );
        fb.push_exact_bf16(
            &format!("{prefix}.v_proj.weight"),
            layer,
            "attn",
            &[256, h],
            &rand_vec(rng, 256 * h, 0.03),
        );
        fb.push_exact_bf16(
            &format!("{prefix}.indexer.index_qk_proj.weight"),
            layer,
            "attn",
            &[384, h],
            &rand_vec(rng, 384 * h, 0.03),
        );
        fb.push_plain8(
            &format!("{prefix}.o_proj.weight"),
            layer,
            "attn",
            h,
            2048,
            2048,
            128,
            Some(&o_sign),
            rng,
        );
    }
    fb.push_exact_bf16(
        &format!("{prefix}.q_norm.weight"),
        layer,
        "norm",
        &[256],
        &rand_vec(rng, 256, 0.05),
    );
    fb.push_exact_bf16(
        &format!("{prefix}.k_norm.weight"),
        layer,
        "norm",
        &[256],
        &rand_vec(rng, 256, 0.05),
    );
    fb.push_exact_bf16(
        &format!("{prefix}.indexer.q_layernorm.weight"),
        layer,
        "norm",
        &[128],
        &rand_vec(rng, 128, 0.05),
    );
    fb.push_exact_bf16(
        &format!("{prefix}.indexer.k_layernorm.weight"),
        layer,
        "norm",
        &[128],
        &rand_vec(rng, 128, 0.05),
    );
}
