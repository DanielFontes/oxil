use std::error::Error;
use std::fs;

use super::{
    GgmlType, GgufCatalog, GgufFile, GgufValue, dequantize_row, e8m0_to_f32_half, f16_bits_to_f32,
};

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(buf, v);
}

fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, vals: &[String]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_str(buf, v);
    }
}

fn build_synthetic_gguf(
    arch: &str,
    large_tokens: &[String],
    tensors: &[(&str, &[u64], GgmlType, &[u8])],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes()); // n_kv
    push_kv_str(&mut buf, "general.architecture", arch);
    push_kv_u32(&mut buf, "nemochonk.block_count", 40);
    push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", large_tokens);

    let mut rel_off = 0u64;
    let mut rel_offsets = Vec::new();
    for (name, dims, ty, data) in tensors {
        push_str(&mut buf, name);
        let ndim = u32::try_from(dims.len()).unwrap_or(0);
        buf.extend_from_slice(&ndim.to_le_bytes());
        for &d in *dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.as_u32().to_le_bytes());
        buf.extend_from_slice(&rel_off.to_le_bytes());
        rel_offsets.push(rel_off);
        let padded = (data.len() as u64).div_ceil(32) * 32;
        rel_off += padded;
    }

    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    let data_start = buf.len();
    for ((_, _, _, data), r_off) in tensors.iter().zip(rel_offsets.iter()) {
        let target = data_start + usize::try_from(*r_off).unwrap_or(0);
        while buf.len() < target {
            buf.push(0);
        }
        buf.extend_from_slice(data);
    }
    buf
}

#[test]
fn parses_gguf_v3_lazy_arrays_and_audits_mixed_types() -> Result<(), Box<dyn Error>> {
    let dir = std::env::temp_dir().join(format!("oxil_gguf_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let path = dir.join("test_nemochonk.gguf");

    // 700 tokens triggers LazyArray (> 512 threshold)
    let tokens: Vec<String> = (0..700).map(|i| format!("tok_{i}")).collect();
    let embd = vec![0u8; 32 * 4 * 2]; // [32, 4] BF16
    let q8_row = vec![0u8; 34 * 2]; // [64] Q8_0
    let iq3s_blk = vec![0u8; 110]; // [256] IQ3_S

    let raw = build_synthetic_gguf(
        "nemochonk",
        &tokens,
        &[
            ("token_embd.weight", &[32, 4], GgmlType::Bf16, &embd),
            ("blk.0.ffn_down.weight", &[64], GgmlType::Q8_0, &q8_row),
            ("blk.0.attn_k.weight", &[256], GgmlType::Iq3S, &iq3s_blk),
        ],
    );
    fs::write(&path, &raw)?;

    let gf = GgufFile::open(&path)?;
    assert_eq!(gf.version, 3);
    assert_eq!(
        gf.metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str),
        Some("nemochonk")
    );
    assert!(matches!(
        gf.metadata.get("tokenizer.ggml.tokens"),
        Some(GgufValue::LazyArray { count: 700, .. })
    ));
    let decoded_tokens = gf
        .get_string_array("tokenizer.ggml.tokens")?
        .ok_or("missing lazy tokens")?;
    assert_eq!(decoded_tokens.len(), 700);
    assert_eq!(decoded_tokens[0], "tok_0");
    assert_eq!(decoded_tokens[699], "tok_699");

    let cat = GgufCatalog::open(&dir)?;
    let report = cat.audit();
    report.ensure_supported()?;
    assert_eq!(report.architecture, "nemochonk");
    assert_eq!(report.tensor_count, 3);
    assert_eq!(report.token_embd_bytes, 256);
    assert_eq!(report.gpu_weight_bytes, 68 + 110);
    assert_eq!(
        cat.require("token_embd.weight")?.info.row_major_shape(),
        vec![4, 32]
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn row_major_shape_strips_ggml_4d_singleton_padding() {
    let mk = |ggml_dims: &[u64]| super::GgufTensorInfo {
        name: "t".to_owned(),
        ggml_dims: ggml_dims.to_vec(),
        ggml_type: GgmlType::F32,
        file_offset: 0,
        byte_len: 0,
    };
    assert_eq!(
        mk(&[3072, 262_144, 1, 1]).row_major_shape(),
        vec![262_144, 3072]
    );
    assert_eq!(
        mk(&[768, 4096, 512, 1]).row_major_shape(),
        vec![512, 4096, 768]
    );
    assert_eq!(mk(&[3072, 1, 1, 1]).row_major_shape(), vec![3072]);
    assert_eq!(mk(&[3, 3, 1, 1]).row_major_shape(), vec![3, 3]);
    assert_eq!(mk(&[1, 1, 1, 1]).row_major_shape(), vec![1]);
}

#[test]
fn audit_rejects_unsupported_ggml_type_cleanly() -> Result<(), Box<dyn Error>> {
    let dir = std::env::temp_dir().join(format!("oxil_gguf_unsup_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let path = dir.join("unsup.gguf");
    let tq1_blk = vec![0u8; 54];
    let raw = build_synthetic_gguf(
        "llama",
        &["a".to_owned()],
        &[("blk.0.attn_q.weight", &[256], GgmlType::Tq1_0, &tq1_blk)],
    );
    fs::write(&path, &raw)?;
    let cat = GgufCatalog::open(&path)?;
    let err_res = cat.audit().ensure_supported();
    assert!(err_res.is_err());
    if let Err(err) = err_res {
        assert!(err.to_string().contains("TQ1_0"));
        assert!(err.to_string().contains("blk.0.attn_q.weight"));
    }
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn f16_and_e8m0_conversions_match_ieee() {
    assert!((f16_bits_to_f32(0x3C00) - 1.0).abs() < 1e-7);
    assert!((f16_bits_to_f32(0xBC00) + 1.0).abs() < 1e-7);
    assert!((f16_bits_to_f32(0x3800) - 0.5).abs() < 1e-7);
    assert!((f16_bits_to_f32(0x0000)).abs() < f32::EPSILON);
    assert!((f16_bits_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
    // E8M0 half-scale: 127 -> 0.5, 128 -> 1.0, 129 -> 2.0
    assert!((e8m0_to_f32_half(127) - 0.5).abs() < 1e-7);
    assert!((e8m0_to_f32_half(128) - 1.0).abs() < 1e-7);
    assert!((e8m0_to_f32_half(129) - 2.0).abs() < 1e-7);
}

#[test]
fn all_13_ggml_dequantizers_match_libggml_oracle_bit_exact() -> Result<(), Box<dyn Error>> {
    // Ground-truth vectors generated directly by upstream libggml-base (`ggml_get_type_traits(t)->to_float`)
    // on deterministic byte pattern `(b * 37 + i * 19 + 7) & 0xFF` with valid finite f16/e8m0 scales.
    // Tuple: (GgmlType, y[0], y[17], y[511], sum(y), sum((i+1)*y[i]))
    let oracle: &[(GgmlType, f64, f64, f64, f64, f64)] = &[
        (GgmlType::Q8_0, 22.5, 56.0, -45.5, 256.0, 105_280.0),
        (GgmlType::Q4K, 58.75, 87.25, 233.0, 56_232.0, 14_862_672.0),
        (GgmlType::Q6K, 816.5, 450.0, 416.5, -8_302.0, -4_204_106.0),
        (GgmlType::Iq4Nl, 34.5, -24.5, -5.0, -1_536.5, -448_011.5),
        (
            GgmlType::Iq4Xs,
            -734.5,
            -247.0,
            162.5,
            16_500.0,
            3_612_560.5,
        ),
        (GgmlType::Iq3S, -38.5, -38.5, -67.5, -879.0, -216_307.0),
        (GgmlType::Iq3Xxs, -17.5, 12.5, -85.25, 472.5, -261_343.0),
        (GgmlType::Iq2S, -5.5, -8.5, -7.8125, 111.875, -35_675.625),
        (
            GgmlType::Iq2Xs,
            13.5,
            -77.9375,
            -51.0625,
            -1_118.25,
            -532_058.312_5,
        ),
        (
            GgmlType::Iq2Xxs,
            -11.5,
            -11.5,
            -48.4375,
            -124.5625,
            -116_710.187_5,
        ),
        (GgmlType::Iq1S, -0.3125, -2.8125, 3.9375, 23.5, 16_234.0),
        (GgmlType::Iq1M, 8.4375, -2.8125, -0.0625, -66.0, -30_125.5),
        (GgmlType::Mxfp4, -2.0, 2.0, 8.0, -7.0, -5_089.0),
    ];

    for &(ty, exp_y0, exp_y17, exp_y511, exp_sum, exp_wsum) in oracle {
        let k = 512usize;
        let nbytes = ty.row_bytes(k)?;
        let mut src = vec![0u8; nbytes];
        let nb = k / ty.block_elements();
        let bsz = ty.block_bytes();
        for b in 0..nb {
            let blk = &mut src[b * bsz..(b + 1) * bsz];
            for (i, byte) in blk.iter_mut().enumerate() {
                *byte = u8::try_from((b * 37 + i * 19 + 7) & 0xFF).unwrap_or(0);
            }
            match ty {
                GgmlType::Q6K => {
                    blk[208] = 0x00;
                    blk[209] = 0x38;
                }
                GgmlType::Q4K => {
                    blk[0] = 0x00;
                    blk[1] = 0x38;
                    blk[2] = 0x00;
                    blk[3] = 0x34;
                }
                GgmlType::Iq1M => {
                    // Encode valid f16 = 0x3800 into top nibbles of scales[0..8]
                    blk[49] &= 0x0F;
                    blk[51] &= 0x0F;
                    blk[53] = (blk[53] & 0x0F) | 0x80;
                    blk[55] = (blk[55] & 0x0F) | 0x30;
                }
                GgmlType::Mxfp4 => {
                    blk[0] = 128; // 1.0 half-scale
                }
                _ => {
                    blk[0] = 0x00;
                    blk[1] = 0x38;
                }
            }
        }
        let mut out = vec![0.0f32; k];
        dequantize_row(ty, &src, &mut out)?;
        assert!(
            out.iter().all(|v| v.is_finite()),
            "non-finite output for {}",
            ty.name()
        );
        let sum: f64 = out.iter().map(|&v| f64::from(v)).sum();
        let wsum: f64 = out
            .iter()
            .enumerate()
            .map(|(i, &v)| f64::from(u32::try_from(i + 1).unwrap_or(0)) * f64::from(v))
            .sum();
        assert!(
            (f64::from(out[0]) - exp_y0).abs() < 1e-6,
            "{}: y[0] got {} != expected {exp_y0}",
            ty.name(),
            out[0]
        );
        assert!(
            (f64::from(out[17]) - exp_y17).abs() < 1e-6,
            "{}: y[17] got {} != expected {exp_y17}",
            ty.name(),
            out[17]
        );
        assert!(
            (f64::from(out[511]) - exp_y511).abs() < 1e-6,
            "{}: y[511] got {} != expected {exp_y511}",
            ty.name(),
            out[511]
        );
        assert!(
            (sum - exp_sum).abs() < 1e-4,
            "{}: sum got {sum} != expected {exp_sum}",
            ty.name()
        );
        assert!(
            (wsum - exp_wsum).abs() < 1e-2,
            "{}: wsum got {wsum} != expected {exp_wsum}",
            ty.name()
        );
    }
    Ok(())
}
