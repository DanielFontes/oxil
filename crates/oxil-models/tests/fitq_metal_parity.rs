#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::type_complexity,
    clippy::too_many_lines
)]

//! Exhaustive Metal GPU numerical parity and 0-ULP `L=8 == L=1` verification for FITQ v1.0 / `oQh` v2.

use oxil_backend::{
    ComputeBackend, FitqPlain8LinearParams, FitqTrellisLinearParams, MlxBackend, RawDType, Tensor,
    TensorShape, require_metal_backend,
};
use oxil_models::fitq::{
    TrellisCode, decode_packed_rows, decode_tile, dequantize_oqh_v2_dense_cpu, fwht_f64_in_place,
    repack_tile_words, unpack_signs, unrotate_f64_to_f32,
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
        let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn u32_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn tensor_u32(
    backend: &MlxBackend,
    words: &[u32],
    dims: Vec<usize>,
) -> Result<Tensor, Box<dyn std::error::Error>> {
    Ok(backend.tensor_from_raw_bytes(&u32_bytes(words), &TensorShape::new(dims), RawDType::U32)?)
}

fn tensor_u8(
    backend: &MlxBackend,
    bytes: &[u8],
    dims: Vec<usize>,
) -> Result<Tensor, Box<dyn std::error::Error>> {
    Ok(backend.tensor_from_raw_bytes(bytes, &TensorShape::new(dims), RawDType::U8)?)
}

fn rel_l2(got: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(g.is_finite(), "non-finite GPU output: {g}");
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

fn make_sign_words(rng: &mut Rng, len: usize) -> Vec<u32> {
    let n_words = len.div_ceil(32);
    let mut words: Vec<u32> = (0..n_words).map(|_| rng.next_u32()).collect();
    let rem = len % 32;
    if rem != 0
        && let Some(last) = words.last_mut()
    {
        *last &= (1u32 << rem) - 1;
    }
    words
}

fn make_random_trellis_matrix(
    rng: &mut Rng,
    code: TrellisCode,
    n_rows: usize,
    k_cols: usize,
    rot_in: usize,
    rot_out: usize,
) -> Result<
    (
        Vec<u32>,
        Vec<f32>,
        Option<Vec<u32>>,
        Option<Vec<u32>>,
        Vec<f32>,
    ),
    Box<dyn std::error::Error>,
> {
    let n_tiles = (n_rows / 16) * (k_cols / 16);
    let canonical: Vec<u32> = (0..n_tiles * code.tile_words())
        .map(|_| rng.next_u32())
        .collect();
    let repacked = repack_tile_words(&canonical, n_rows, k_cols, code)?;
    let rscale: Vec<f32> = (0..n_rows)
        .map(|_| 0.01 + 0.04 * (rng.next_f32() * 0.5 + 0.5))
        .collect();
    let isign = (rot_in > 1).then(|| make_sign_words(rng, k_cols));
    let osign = (rot_out > 1).then(|| make_sign_words(rng, n_rows));

    let dense_cpu = if let (Some(isig), Some(osig)) = (&isign, &osign) {
        dequantize_oqh_v2_dense_cpu(
            &repacked, &rscale, isig, osig, code, n_rows, k_cols, rot_in, rot_out,
        )?
    } else {
        let mut rotated = vec![0.0_f32; n_rows * k_cols];
        let k_tiles = k_cols / 16;
        let w_tile = code.tile_words();
        let mut tile_q = [0u8; 256];
        for tr in 0..(n_rows / 16) {
            for tc in 0..k_tiles {
                let start = (tr * k_tiles + tc) * w_tile;
                decode_tile(&canonical[start..start + w_tile], code, &mut tile_q)?;
                for lr in 0..16 {
                    let row = tr * 16 + lr;
                    let sc = rscale[row];
                    for lc in 0..16 {
                        let q = tile_q[lr * 16 + lc];
                        rotated[row * k_cols + tc * 16 + lc] = (f32::from(q) - code.centre()) * sc;
                    }
                }
            }
        }
        let is_bits = isign
            .as_deref()
            .map(|w| unpack_signs(w, k_cols))
            .transpose()?;
        let os_bits = osign
            .as_deref()
            .map(|w| unpack_signs(w, n_rows))
            .transpose()?;
        unrotate_f64_to_f32(
            &rotated,
            n_rows,
            k_cols,
            is_bits.as_deref(),
            rot_in,
            os_bits.as_deref(),
            rot_out,
        )?
    };
    Ok((repacked, rscale, isign, osign, dense_cpu))
}

#[test]
fn fitq_repack_tiles_gpu_matches_cpu_all_7_codes() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let mut rng = Rng::new(0xFA11_0001);
    for &code in &TrellisCode::ALL {
        for &(n_rows, k_cols) in &[(32usize, 512usize), (48, 112), (32, 624)] {
            let n_words = (n_rows / 16) * (k_cols / 16) * code.tile_words();
            let canonical: Vec<u32> = (0..n_words).map(|_| rng.next_u32()).collect();
            let cpu_repacked = repack_tile_words(&canonical, n_rows, k_cols, code)?;
            let src_gpu = tensor_u32(&backend, &canonical, vec![n_words])?;
            let dst_gpu = backend.fitq_repack_tiles(&src_gpu, n_rows, k_cols, code.code_id())?;
            backend.eval(&dst_gpu)?;
            let got_f32 = backend.cast_f32(&dst_gpu)?;
            // Compare exact integer values by reinterpreting via i64 cast.
            let got_i64 = backend
                .reshape(&dst_gpu, &[i32::try_from(n_words)?])?
                .to_vec_i64()?;
            assert_eq!(got_f32.shape(), dst_gpu.shape());
            assert_eq!(got_i64.len(), cpu_repacked.len());
            for (i, (&g, &e)) in got_i64.iter().zip(cpu_repacked.iter()).enumerate() {
                assert_eq!(
                    g,
                    i64::from(e),
                    "{}: mismatch at word {i} for [{n_rows}, {k_cols}]",
                    code.as_str()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn fitq_rotate_in_gpu_matches_cpu_and_zero_ulp_l8() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let mut rng = Rng::new(0xFA11_0002);
    for &rot_in in &[1usize, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
        let k = if rot_in == 1 {
            64
        } else if rot_in <= 1024 {
            rot_in * 2
        } else {
            rot_in
        };
        let m = 8usize;
        let x_data: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 1.5).collect();
        let isign_words = (rot_in > 1).then(|| make_sign_words(&mut rng, k));
        let isign_bits = isign_words
            .as_deref()
            .map(|w| unpack_signs(w, k))
            .transpose()?;

        let mut cpu_rot = vec![0.0_f32; m * k];
        for r in 0..m {
            let mut row: Vec<f64> = x_data[r * k..(r + 1) * k]
                .iter()
                .enumerate()
                .map(|(c, &v)| {
                    let flip = isign_bits.as_ref().is_some_and(|b| b[c] != 0);
                    if flip { -f64::from(v) } else { f64::from(v) }
                })
                .collect();
            fwht_f64_in_place(&mut row, rot_in)?;
            for (c, &v) in row.iter().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                {
                    cpu_rot[r * k + c] = v as f32;
                }
            }
        }

        let x_gpu = backend.tensor_from_f32(&x_data, &TensorShape::new(vec![m, k]))?;
        let isig_gpu = isign_words
            .as_deref()
            .map(|w| tensor_u32(&backend, w, vec![w.len()]))
            .transpose()?;
        let (x_rot_gpu, x_sum_gpu) =
            backend.fitq_rotate_in(&x_gpu, isig_gpu.as_ref(), i32::try_from(rot_in)?)?;
        let got_rot = x_rot_gpu.to_vec_f32()?;
        let got_sum = x_sum_gpu.to_vec_f32()?;

        let err = rel_l2(&got_rot, &cpu_rot);
        assert!(err < 2e-3, "rot_in={rot_in}: rel_l2={err}");
        for r in 0..m {
            let exact_half_sum: f64 = got_rot[r * k..(r + 1) * k]
                .iter()
                .map(|&v| f64::from(v))
                .sum();
            let sum_diff = (f64::from(got_sum[r]) - exact_half_sum).abs();
            assert!(
                sum_diff < 1e-3 * exact_half_sum.abs().max(1.0),
                "rot_in={rot_in} row={r}: sum mismatch gpu={} cpu={exact_half_sum}",
                got_sum[r]
            );
        }

        // Strict 0-ULP L=8 == L=1 parity on x_rot and x_sum.
        for r in 0..m {
            let x1 = backend
                .tensor_from_f32(&x_data[r * k..(r + 1) * k], &TensorShape::new(vec![1, k]))?;
            let (r1, s1) =
                backend.fitq_rotate_in(&x1, isig_gpu.as_ref(), i32::try_from(rot_in)?)?;
            let r1_v = r1.to_vec_f32()?;
            let s1_v = s1.to_vec_f32()?;
            for c in 0..k {
                assert_eq!(
                    got_rot[r * k + c].to_bits(),
                    r1_v[c].to_bits(),
                    "rot_in={rot_in} row={r} col={c}: L=8 vs L=1 bit mismatch"
                );
            }
            assert_eq!(got_sum[r].to_bits(), s1_v[0].to_bits());
        }
    }
    Ok(())
}

#[test]
fn fitq_trellis_qmv_gemm_and_zero_ulp_l8_all_7_codes() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let mut rng = Rng::new(0xFA11_0003);

    // Exercise split-K = 1, split-K > 1, non-512-aligned K, and multiple (rot_in, rot_out) configs.
    let cases: &[(usize, usize, usize, usize)] = &[
        (128, 2048, 2048, 128), // S=4 split-K, oQh v2 default
        (256, 512, 512, 128),   // S=1, oQh v2 down_proj shape
        (48, 112, 16, 16),      // non-128 N, non-512 K, rot=16
        (64, 128, 1, 1),        // unrotated .fitq tensor
    ];

    for &code in &TrellisCode::ALL {
        for &(n_rows, k_cols, rot_in, rot_out) in cases {
            let (repacked, rscale, isign, osign, dense_cpu) =
                make_random_trellis_matrix(&mut rng, code, n_rows, k_cols, rot_in, rot_out)?;
            let w_gpu = tensor_u32(&backend, &repacked, vec![repacked.len()])?;
            let rs_gpu = backend.tensor_from_f32(&rscale, &TensorShape::new(vec![n_rows]))?;
            let is_gpu = isign
                .as_deref()
                .map(|w| tensor_u32(&backend, w, vec![w.len()]))
                .transpose()?;
            let os_gpu = osign
                .as_deref()
                .map(|w| tensor_u32(&backend, w, vec![w.len()]))
                .transpose()?;
            let params = FitqTrellisLinearParams {
                words: &w_gpu,
                rscale: &rs_gpu,
                isign: is_gpu.as_ref(),
                osign: os_gpu.as_ref(),
                out_features: n_rows,
                in_features: k_cols,
                code_id: code.code_id(),
                rot_in: i32::try_from(rot_in)?,
                rot_out: i32::try_from(rot_out)?,
            };

            // Strongly DC-biased input tests our exact `C0 + DELTA_C * x_sum` handling for t2/t2p5/t3.
            let m_qmv = 8usize;
            let x_qmv: Vec<f32> = (0..m_qmv * k_cols)
                .map(|_| 2.25 + rng.next_f32() * 1.2)
                .collect();
            let cpu_qmv = matmul_ref_f64(&x_qmv, &dense_cpu, m_qmv, n_rows, k_cols);

            let x_f32 = backend.tensor_from_f32(&x_qmv, &TensorShape::new(vec![m_qmv, k_cols]))?;
            let y_qmv_f32 = backend.fitq_trellis_qmv(&x_f32, &params)?.to_vec_f32()?;
            let err_qmv = rel_l2(&y_qmv_f32, &cpu_qmv);
            assert!(
                err_qmv < 2e-3,
                "{} [{n_rows},{k_cols}] rot=({rot_in},{rot_out}) QMV f32 rel_l2={err_qmv}",
                code.as_str()
            );

            // Strict 0-ULP L=8 == L=1 parity in BF16 (the exact serving dtype).
            let x_bf16 = backend.cast_bf16(&x_f32)?;
            let y_qmv_bf8 = backend.fitq_trellis_qmv(&x_bf16, &params)?.to_vec_f32()?;
            for l in 0..m_qmv {
                let x1_f32 = backend.tensor_from_f32(
                    &x_qmv[l * k_cols..(l + 1) * k_cols],
                    &TensorShape::new(vec![1, k_cols]),
                )?;
                let x1_bf = backend.cast_bf16(&x1_f32)?;
                let y1_bf = backend.fitq_trellis_qmv(&x1_bf, &params)?.to_vec_f32()?;
                for c in 0..n_rows {
                    assert_eq!(
                        y_qmv_bf8[l * n_rows + c].to_bits(),
                        y1_bf[c].to_bits(),
                        "{} [{n_rows},{k_cols}] row={l} col={c}: QMV L=8 vs L=1 ULP mismatch!",
                        code.as_str()
                    );
                }
            }

            // Prefill 16.0 KB GEMM parity (M=35 crosses BM=32 tile boundary!).
            let m_gemm = 35usize;
            let x_gemm: Vec<f32> = (0..m_gemm * k_cols)
                .map(|_| 1.75 + rng.next_f32() * 1.1)
                .collect();
            let cpu_gemm = matmul_ref_f64(&x_gemm, &dense_cpu, m_gemm, n_rows, k_cols);
            let xg_gpu =
                backend.tensor_from_f32(&x_gemm, &TensorShape::new(vec![m_gemm, k_cols]))?;
            let yg_gpu = backend.fitq_trellis_gemm(&xg_gpu, &params)?.to_vec_f32()?;
            let err_gemm = rel_l2(&yg_gpu, &cpu_gemm);
            assert!(
                err_gemm < 2.5e-3,
                "{} [{n_rows},{k_cols}] rot=({rot_in},{rot_out}) GEMM f32 rel_l2={err_gemm}",
                code.as_str()
            );
        }
    }
    Ok(())
}

#[test]
fn fitq_plain8_qmv_gemm_and_zero_ulp_l8() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let mut rng = Rng::new(0xFA11_0004);
    let cases: &[(usize, usize, usize, usize)] = &[
        (128, 512, 512, 128),
        (64, 128, 64, 32),
        (19, 37, 1, 1), // non-multiple-of-4 unrotated plain8 edge case
    ];
    for &(n_rows, k_cols, rot_in, rot_out) in cases {
        let q_bytes: Vec<u8> = (0..n_rows * k_cols)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let rscale: Vec<f32> = (0..n_rows)
            .map(|_| 0.005 + 0.02 * (rng.next_f32() * 0.5 + 0.5))
            .collect();
        let isign = (rot_in > 1).then(|| make_sign_words(&mut rng, k_cols));
        let osign = (rot_out > 1).then(|| make_sign_words(&mut rng, n_rows));

        let mut rotated = vec![0.0_f32; n_rows * k_cols];
        for r in 0..n_rows {
            for c in 0..k_cols {
                rotated[r * k_cols + c] = (f32::from(q_bytes[r * k_cols + c]) - 128.0) * rscale[r];
            }
        }
        let is_bits = isign
            .as_deref()
            .map(|w| unpack_signs(w, k_cols))
            .transpose()?;
        let os_bits = osign
            .as_deref()
            .map(|w| unpack_signs(w, n_rows))
            .transpose()?;
        let dense_cpu = unrotate_f64_to_f32(
            &rotated,
            n_rows,
            k_cols,
            is_bits.as_deref(),
            rot_in,
            os_bits.as_deref(),
            rot_out,
        )?;

        let q_gpu = tensor_u8(&backend, &q_bytes, vec![n_rows, k_cols])?;
        let rs_gpu = backend.tensor_from_f32(&rscale, &TensorShape::new(vec![n_rows]))?;
        let is_gpu = isign
            .as_deref()
            .map(|w| tensor_u32(&backend, w, vec![w.len()]))
            .transpose()?;
        let os_gpu = osign
            .as_deref()
            .map(|w| tensor_u32(&backend, w, vec![w.len()]))
            .transpose()?;
        let params = FitqPlain8LinearParams {
            q: &q_gpu,
            rscale: &rs_gpu,
            isign: is_gpu.as_ref(),
            osign: os_gpu.as_ref(),
            rot_in: i32::try_from(rot_in)?,
            rot_out: i32::try_from(rot_out)?,
        };

        let x_data: Vec<f32> = (0..8 * k_cols).map(|_| rng.next_f32()).collect();
        let cpu_qmv = matmul_ref_f64(&x_data, &dense_cpu, 8, n_rows, k_cols);
        let x_gpu = backend.tensor_from_f32(&x_data, &TensorShape::new(vec![8, k_cols]))?;
        let y_qmv = backend.fitq_plain8_qmv(&x_gpu, &params)?.to_vec_f32()?;
        assert!(rel_l2(&y_qmv, &cpu_qmv) < 2e-3);

        // 0-ULP L=8 == L=1
        for l in 0..8 {
            let x1 = backend.tensor_from_f32(
                &x_data[l * k_cols..(l + 1) * k_cols],
                &TensorShape::new(vec![1, k_cols]),
            )?;
            let y1 = backend.fitq_plain8_qmv(&x1, &params)?.to_vec_f32()?;
            for c in 0..n_rows {
                assert_eq!(y_qmv[l * n_rows + c].to_bits(), y1[c].to_bits());
            }
        }

        // Prefill GEMM (M = 37)
        let xg_data: Vec<f32> = (0..37 * k_cols).map(|_| rng.next_f32()).collect();
        let cpu_gemm = matmul_ref_f64(&xg_data, &dense_cpu, 37, n_rows, k_cols);
        let xg = backend.tensor_from_f32(&xg_data, &TensorShape::new(vec![37, k_cols]))?;
        let yg = backend.fitq_plain8_gemm(&xg, &params)?.to_vec_f32()?;
        assert!(rel_l2(&yg, &cpu_gemm) < 2.5e-3);
    }
    Ok(())
}

#[test]
fn fitq_decode_int8row_and_packedrow_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let mut rng = Rng::new(0xFA11_0005);

    // 1. int8row
    let rows = 16usize;
    let cols = 96usize;
    let q_bytes: Vec<u8> = (0..rows * cols)
        .map(|_| (rng.next_u32() & 0xFF) as u8)
        .collect();
    let rscale: Vec<f32> = (0..rows)
        .map(|_| 0.02 + 0.05 * rng.next_f32().abs())
        .collect();
    let q_t = tensor_u8(&backend, &q_bytes, vec![rows, cols])?;
    let rs_t = backend.tensor_from_f32(&rscale, &TensorShape::new(vec![rows]))?;
    let idx = backend.tensor_from_i32(&[3, 0, 15, 7], &TensorShape::new(vec![2, 2]))?;
    let got_i8 = backend
        .fitq_decode_int8row(&q_t, &rs_t, &idx)?
        .to_vec_f32()?;
    let mut exp_i8 = Vec::with_capacity(4 * cols);
    for &r in &[3usize, 0, 15, 7] {
        for c in 0..cols {
            exp_i8.push((f32::from(q_bytes[r * cols + c]) - 128.0) * rscale[r]);
        }
    }
    assert!(rel_l2(&got_i8, &exp_i8) < 5e-3);
    let idx_single = backend.tensor_from_i32(&[15], &TensorShape::new(vec![1]))?;
    let single_i8 = backend
        .fitq_decode_int8row(&q_t, &rs_t, &idx_single)?
        .to_vec_f32()?;
    assert!(rel_l2(&single_i8, &exp_i8[2 * cols..3 * cols]) < 5e-3);

    // Out-of-bounds / negative indices must safely return zeros (zero OOB GPU reads).
    let idx_oob = backend.tensor_from_i32(&[-1, 999], &TensorShape::new(vec![2]))?;
    let got_oob = backend
        .fitq_decode_int8row(&q_t, &rs_t, &idx_oob)?
        .to_vec_f32()?;
    assert!(got_oob.iter().all(|&v| v == 0.0));

    // 2. packedrow across ALL 7 codes with tail ring (cols = 320 = 256 + 64!)
    let p_cols = 320usize;
    for &code in &TrellisCode::ALL {
        let rw = oxil_models::fitq::row_words(p_cols, code)?;
        let words: Vec<u32> = (0..rows * rw).map(|_| rng.next_u32()).collect();
        let cpu_q = decode_packed_rows(&words, rows, p_cols, code)?;
        let w_t = tensor_u32(&backend, &words, vec![rows, rw])?;
        let got_pr = backend
            .fitq_decode_packedrow(&w_t, &rs_t, &idx, p_cols, code.code_id())?
            .to_vec_f32()?;
        let mut exp_pr = Vec::with_capacity(4 * p_cols);
        for &r in &[3usize, 0, 15, 7] {
            for c in 0..p_cols {
                exp_pr.push((f32::from(cpu_q[r * p_cols + c]) - code.centre()) * rscale[r]);
            }
        }
        assert!(
            rel_l2(&got_pr, &exp_pr) < 5e-3,
            "packedrow {} rel_l2 too high",
            code.as_str()
        );
        let idx7 = backend.tensor_from_i32(&[7], &TensorShape::new(vec![1]))?;
        let single_pr = backend
            .fitq_decode_packedrow(&w_t, &rs_t, &idx7, p_cols, code.code_id())?
            .to_vec_f32()?;
        assert!(rel_l2(&single_pr, &exp_pr[3 * p_cols..4 * p_cols]) < 5e-3);

        let oob_pr = backend
            .fitq_decode_packedrow(&w_t, &rs_t, &idx_oob, p_cols, code.code_id())?
            .to_vec_f32()?;
        assert!(oob_pr.iter().all(|&v| v == 0.0));
    }

    // Mismatched `packedrow` row width must be rejected cleanly by C++ validation.
    let short_words = tensor_u32(&backend, &vec![0u32; rows * 16], vec![rows, 16])?;
    assert!(
        backend
            .fitq_decode_packedrow(&short_words, &rs_t, &idx, p_cols, TrellisCode::T4.code_id())
            .is_err()
    );
    Ok(())
}

#[test]
fn fitq_metal_one_by_one_constant_space_edge_cases() -> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();

    // 1x1 `rotate_in(rot_in=1)` + `plain8` (both 1-element inputs bind as Metal `constant`).
    let x1 = backend.tensor_from_f32(&[3.5], &TensorShape::new(vec![1, 1]))?;
    let (xr, xs) = backend.fitq_rotate_in(&x1, None, 1)?;
    assert!((xr.to_vec_f32()?[0] - 3.5).abs() < 1e-3);
    assert!((xs.to_vec_f32()?[0] - 3.5).abs() < 1e-3);

    let q1 = tensor_u8(&backend, &[130u8], vec![1, 1])?;
    let rs1 = backend.tensor_from_f32(&[0.5], &TensorShape::new(vec![1]))?;
    let p8 = FitqPlain8LinearParams {
        q: &q1,
        rscale: &rs1,
        isign: None,
        osign: None,
        rot_in: 1,
        rot_out: 1,
    };
    let y_qmv = backend.fitq_plain8_qmv(&x1, &p8)?.to_vec_f32()?;
    let y_gemm = backend.fitq_plain8_gemm(&x1, &p8)?.to_vec_f32()?;
    assert!((y_qmv[0] - 3.5).abs() < 1e-2);
    assert!((y_gemm[0] - 3.5).abs() < 1e-2);
    Ok(())
}
