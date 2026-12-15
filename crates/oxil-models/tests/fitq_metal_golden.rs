#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

//! Metal GPU execution of all vendored FITQ v1.0 CC-BY-4.0 golden containers (`ends.fitq`,
//! `rows.fitq`, `drafter.fitq`) verified against `FitqFile::decode_tensor_cpu`.

use std::path::PathBuf;

use oxil_backend::{
    ComputeBackend, FitqPlain8LinearParams, FitqTrellisLinearParams, RawDType, TensorShape,
    require_metal_backend,
};
use oxil_models::fitq::{DecodedFitqTensor, FitqFile, FitqTensorKind, f16_to_f32, row_words};

fn rel_l2(got: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(g.is_finite(), "non-finite GPU value: {g}");
        let d = f64::from(g) - f64::from(e);
        num += d * d;
        den += f64::from(e) * f64::from(e);
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

fn matmul_ref_f64(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += f64::from(x[r * k + j]) * f64::from(w[c * k + j]);
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                out[r * n + c] = acc as f32;
            }
        }
    }
    out
}

fn pseudo_input(seed: u64, len: usize) -> Vec<f32> {
    let mut st = seed;
    (0..len)
        .map(|_| {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((st >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
#[test]
fn fitq_golden_containers_execute_on_metal_gpu() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fitq");
    let mut checked_tensors = 0usize;

    for fname in ["ends.fitq", "rows.fitq", "drafter.fitq"] {
        let fitq = FitqFile::open(&fixtures.join(fname), true)?;
        for (name, rec) in &fitq.header().tensors {
            match &rec.kind {
                FitqTensorKind::Packed {
                    code,
                    unit,
                    rot_in,
                    rot_out,
                    sign_in,
                    ..
                } => {
                    let (n_rows, k_cols) = (rec.shape[0], rec.shape[1]);
                    let streams_raw = fitq.part_bytes(name, "streams")?;
                    let scales_raw = fitq.part_bytes(name, "s_row")?;
                    let rscale: Vec<f32> = scales_raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16_to_f32(u16::from_le_bytes(b)) * *unit)
                        .collect();
                    let w_canon = backend.tensor_from_raw_bytes(
                        streams_raw,
                        &TensorShape::new(vec![streams_raw.len() / 4]),
                        RawDType::U32,
                    )?;
                    let w_rep =
                        backend.fitq_repack_tiles(&w_canon, n_rows, k_cols, code.code_id())?;
                    let rs_gpu =
                        backend.tensor_from_f32(&rscale, &TensorShape::new(vec![n_rows]))?;
                    let is_gpu = match sign_in.as_deref() {
                        Some(sname) => {
                            let sb = fitq.part_bytes(sname, "bits")?;
                            Some(backend.tensor_from_raw_bytes(
                                sb,
                                &TensorShape::new(vec![sb.len() / 4]),
                                RawDType::U32,
                            )?)
                        }
                        None => None,
                    };
                    let os_gpu = if *rot_out > 1 {
                        let ob = fitq.part_bytes(name, "out_signs")?;
                        Some(backend.tensor_from_raw_bytes(
                            ob,
                            &TensorShape::new(vec![ob.len() / 4]),
                            RawDType::U32,
                        )?)
                    } else {
                        None
                    };
                    let DecodedFitqTensor::Matrix { orig: cpu_w, .. } =
                        fitq.decode_tensor_cpu(name)?
                    else {
                        return Err(format!("{fname}/{name}: expected Matrix decode").into());
                    };
                    let x_data = pseudo_input(0xA110_0001 + checked_tensors as u64, 12 * k_cols);
                    let cpu_y = matmul_ref_f64(&x_data, &cpu_w, 12, n_rows, k_cols);
                    let params = FitqTrellisLinearParams {
                        words: &w_rep,
                        rscale: &rs_gpu,
                        isign: is_gpu.as_ref(),
                        osign: os_gpu.as_ref(),
                        out_features: n_rows,
                        in_features: k_cols,
                        code_id: code.code_id(),
                        rot_in: i32::try_from(*rot_in)?,
                        rot_out: i32::try_from(*rot_out)?,
                    };
                    let x4 = backend.tensor_from_f32(
                        &x_data[..4 * k_cols],
                        &TensorShape::new(vec![4, k_cols]),
                    )?;
                    let y4 = backend.fitq_trellis_qmv(&x4, &params)?.to_vec_f32()?;
                    assert!(
                        rel_l2(&y4, &cpu_y[..4 * n_rows]) < 2.5e-3,
                        "{fname}/{name}: QMV rel_l2={}",
                        rel_l2(&y4, &cpu_y[..4 * n_rows])
                    );
                    let x12 =
                        backend.tensor_from_f32(&x_data, &TensorShape::new(vec![12, k_cols]))?;
                    let y12 = backend.fitq_trellis_gemm(&x12, &params)?.to_vec_f32()?;
                    assert!(
                        rel_l2(&y12, &cpu_y) < 2.5e-3,
                        "{fname}/{name}: GEMM rel_l2={}",
                        rel_l2(&y12, &cpu_y)
                    );
                    checked_tensors += 1;
                }
                FitqTensorKind::Plain8 {
                    rot_in,
                    rot_out,
                    sign_in,
                } => {
                    let (n_rows, k_cols) = (rec.shape[0], rec.shape[1]);
                    let q_raw = fitq.part_bytes(name, "u8")?;
                    let scales_raw = fitq.part_bytes(name, "s_row")?;
                    let rscale: Vec<f32> = scales_raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
                        .collect();
                    let q_gpu = backend.tensor_from_raw_bytes(
                        q_raw,
                        &TensorShape::new(vec![n_rows, k_cols]),
                        RawDType::U8,
                    )?;
                    let rs_gpu =
                        backend.tensor_from_f32(&rscale, &TensorShape::new(vec![n_rows]))?;
                    let is_gpu = match sign_in.as_deref() {
                        Some(sname) => {
                            let sb = fitq.part_bytes(sname, "bits")?;
                            Some(backend.tensor_from_raw_bytes(
                                sb,
                                &TensorShape::new(vec![sb.len() / 4]),
                                RawDType::U32,
                            )?)
                        }
                        None => None,
                    };
                    let os_gpu = if *rot_out > 1 {
                        let ob = fitq.part_bytes(name, "out_signs")?;
                        Some(backend.tensor_from_raw_bytes(
                            ob,
                            &TensorShape::new(vec![ob.len() / 4]),
                            RawDType::U32,
                        )?)
                    } else {
                        None
                    };
                    let DecodedFitqTensor::Matrix { orig: cpu_w, .. } =
                        fitq.decode_tensor_cpu(name)?
                    else {
                        return Err(format!("{fname}/{name}: expected Matrix decode").into());
                    };
                    let x_data = pseudo_input(0xA110_1001 + checked_tensors as u64, 10 * k_cols);
                    let cpu_y = matmul_ref_f64(&x_data, &cpu_w, 10, n_rows, k_cols);
                    let params = FitqPlain8LinearParams {
                        q: &q_gpu,
                        rscale: &rs_gpu,
                        isign: is_gpu.as_ref(),
                        osign: os_gpu.as_ref(),
                        rot_in: i32::try_from(*rot_in)?,
                        rot_out: i32::try_from(*rot_out)?,
                    };
                    let x4 = backend.tensor_from_f32(
                        &x_data[..4 * k_cols],
                        &TensorShape::new(vec![4, k_cols]),
                    )?;
                    let y4 = backend.fitq_plain8_qmv(&x4, &params)?.to_vec_f32()?;
                    assert!(
                        rel_l2(&y4, &cpu_y[..4 * n_rows]) < 2.5e-3,
                        "{fname}/{name}: plain8 QMV mismatch"
                    );
                    let x10 =
                        backend.tensor_from_f32(&x_data, &TensorShape::new(vec![10, k_cols]))?;
                    let y10 = backend.fitq_plain8_gemm(&x10, &params)?.to_vec_f32()?;
                    assert!(
                        rel_l2(&y10, &cpu_y) < 2.5e-3,
                        "{fname}/{name}: plain8 GEMM mismatch"
                    );
                    checked_tensors += 1;
                }
                FitqTensorKind::Int8Row => {
                    let (rows, cols) = (rec.shape[0], rec.shape[1]);
                    let q_raw = fitq.part_bytes(name, "u8")?;
                    let scales_raw = fitq.part_bytes(name, "scale")?;
                    let rscale: Vec<f32> = scales_raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
                        .collect();
                    let q_gpu = backend.tensor_from_raw_bytes(
                        q_raw,
                        &TensorShape::new(vec![rows, cols]),
                        RawDType::U8,
                    )?;
                    let rs_gpu = backend.tensor_from_f32(&rscale, &TensorShape::new(vec![rows]))?;
                    let idx_v: Vec<i32> =
                        (0..rows).map(|r| i32::try_from(r).unwrap_or(0)).collect();
                    let idx = backend.tensor_from_i32(&idx_v, &TensorShape::new(vec![rows]))?;
                    let got = backend
                        .fitq_decode_int8row(&q_gpu, &rs_gpu, &idx)?
                        .to_vec_f32()?;
                    let DecodedFitqTensor::Table { values: cpu_w, .. } =
                        fitq.decode_tensor_cpu(name)?
                    else {
                        return Err(format!("{fname}/{name}: expected Table decode").into());
                    };
                    assert!(
                        rel_l2(&got, &cpu_w) < 5e-3,
                        "{fname}/{name}: int8row mismatch"
                    );
                    checked_tensors += 1;
                }
                FitqTensorKind::PackedRow { code, unit, .. } => {
                    let (rows, cols) = (rec.shape[0], rec.shape[1]);
                    let rw = row_words(cols, *code)?;
                    let streams_raw = fitq.part_bytes(name, "streams")?;
                    let scales_raw = fitq.part_bytes(name, "scale")?;
                    let rscale: Vec<f32> = scales_raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16_to_f32(u16::from_le_bytes(b)) * *unit)
                        .collect();
                    let w_gpu = backend.tensor_from_raw_bytes(
                        streams_raw,
                        &TensorShape::new(vec![rows, rw]),
                        RawDType::U32,
                    )?;
                    let rs_gpu = backend.tensor_from_f32(&rscale, &TensorShape::new(vec![rows]))?;
                    let idx_v: Vec<i32> =
                        (0..rows).map(|r| i32::try_from(r).unwrap_or(0)).collect();
                    let idx = backend.tensor_from_i32(&idx_v, &TensorShape::new(vec![rows]))?;
                    let got = backend
                        .fitq_decode_packedrow(&w_gpu, &rs_gpu, &idx, cols, code.code_id())?
                        .to_vec_f32()?;
                    let DecodedFitqTensor::Table { values: cpu_w, .. } =
                        fitq.decode_tensor_cpu(name)?
                    else {
                        return Err(format!("{fname}/{name}: expected Table decode").into());
                    };
                    assert!(
                        rel_l2(&got, &cpu_w) < 5e-3,
                        "{fname}/{name}: packedrow mismatch"
                    );
                    checked_tensors += 1;
                }
                FitqTensorKind::Exact { .. } | FitqTensorKind::Signs { .. } => {}
            }
        }
    }
    // 5 packed (ends.fitq) + 3 plain8 (drafter.fitq) + 1 int8row (ends.fitq) + 11 packedrow (ends + rows) = 20
    assert_eq!(
        checked_tensors, 20,
        "expected all 20 golden FITQ GPU tensors verified"
    );
    Ok(())
}
