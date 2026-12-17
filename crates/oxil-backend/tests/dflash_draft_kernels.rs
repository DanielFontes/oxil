//! GPU numerical equivalence tests for `DFlash2` draft-side custom Metal kernels.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use oxil_backend::{BackendError, ComputeBackend, MlxBackend, QuantArgs, Tensor, TensorShape};

fn make_tensor(
    backend: &MlxBackend,
    len: usize,
    shape: Vec<usize>,
    seed: usize,
    bf16: bool,
) -> Result<Tensor, BackendError> {
    #[allow(clippy::cast_precision_loss)]
    let vals: Vec<f32> = (0..len)
        .map(|i| {
            let mut h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(seed as u64);
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            (((h >> 24) % 257) as f32 - 128.0) * 0.004
        })
        .collect();
    let f = backend.tensor_from_f32(&vals, &TensorShape::new(shape))?;
    if bf16 { backend.cast_bf16(&f) } else { Ok(f) }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn metal_dflash_grouped_conv_matches_cpu_with_nonzero_deltas() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (seq_len, taps, groups, group_size) = (8_usize, 2_usize, 128_usize, 16_usize);
    let hidden = groups * group_size;
    let x_vec: Vec<f32> = (0..seq_len * hidden)
        .map(|i| ((i % 37) as f32 - 18.0) * 0.05)
        .collect();
    let d_vec: Vec<f32> = (0..seq_len * taps * groups)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.03)
        .collect();
    let b_vec: Vec<f32> = (0..taps * hidden)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
        .collect();
    let x_t = backend.tensor_from_f32(&x_vec, &TensorShape::new(vec![1, seq_len, hidden]))?;
    let d_t = backend.tensor_from_f32(&d_vec, &TensorShape::new(vec![seq_len, taps, groups]))?;
    let b_t =
        backend.tensor_from_f32(&b_vec, &TensorShape::new(vec![1, taps, groups, group_size]))?;
    let out = backend.dflash_grouped_conv(&x_t, &d_t, &b_t, 2, 128, 16)?;
    let got = out.to_vec_f32()?;
    for pos in 0..seq_len {
        for chan in 0..hidden {
            let grp = chan / group_size;
            let mut acc = 0.0_f32;
            for tap in 0..taps {
                if pos >= tap {
                    let coef =
                        b_vec[tap * hidden + chan] + d_vec[(pos * taps + tap) * groups + grp];
                    acc += coef * x_vec[(pos - tap) * hidden + chan];
                }
            }
            assert!(
                (got[pos * hidden + chan] - acc).abs() < 1e-5,
                "dflash_grouped_conv mismatch at pos={pos}, c={chan}: {} vs {acc}",
                got[pos * hidden + chan]
            );
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn metal_dflash_select_gpu_matches_unfused_exact_at_248k_vocab() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (v, s, k, r) = (248_320_usize, 7_usize, 16_usize, 256_usize);
    let mut logits_v = vec![-12.0_f32; s * v];
    for row in 0..s {
        for rank in 0..24 {
            let tok = (row * 10_007 + rank * 7_919 + 13) % v;
            let score = if rank == 4 {
                20.0 - 3.0 * 0.25
            } else {
                20.0 - (rank as f32) * 0.25
            };
            logits_v[row * v + tok] = score;
        }
    }
    let logits = backend
        .cast_bf16(&backend.tensor_from_f32(&logits_v, &TensorShape::new(vec![1, s, v]))?)?;
    let pred_cb = make_tensor(&backend, v * r, vec![v, r], 301, true)?;
    let succ_cb = make_tensor(&backend, v * r, vec![v, r], 302, true)?;
    let h_proj = make_tensor(&backend, s * r, vec![s, r], 303, true)?;
    let anchor = 42_i32;

    let (ids_g, unary_g, pair_g) =
        backend.dflash_select_gpu(&logits, &h_proj, &pred_cb, &succ_cb, anchor, 1.0, 0.0, 0, 0)?;
    let got_ids = ids_g.to_vec_i64()?;
    let got_u = unary_g.to_vec_f32()?;

    let raw_idx = backend.topk_indices(&logits, 16)?;
    let raw_vals = backend.take_along_axis(&logits, &raw_idx, -1)?;
    let ri = raw_idx.to_vec_i64()?;
    let rv = raw_vals.to_vec_f32()?;
    let mut pred_flat = Vec::with_capacity(s * k);
    let mut succ_flat = Vec::with_capacity(s * k);
    let mut ref_ids = vec![vec![0i32; k]; s];
    for row in 0..s {
        let mut pairs: Vec<(i32, f32)> = (0..k)
            .map(|c| (ri[row * k + c] as i32, rv[row * k + c]))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for c in 0..k {
            assert_eq!(
                got_ids[row * k + c] as i32,
                pairs[c].0,
                "id mismatch row={row} c={c}"
            );
            assert!((got_u[row * k + c] - pairs[c].1).abs() < 1e-4);
            ref_ids[row][c] = pairs[c].0;
        }
        if row == 0 {
            pred_flat.extend(std::iter::repeat_n(anchor, k));
        } else {
            pred_flat.extend_from_slice(&ref_ids[row - 1]);
        }
        succ_flat.extend_from_slice(&ref_ids[row]);
    }
    let pred_t = backend.tensor_from_i32(&pred_flat, &TensorShape::new(vec![s, k]))?;
    let succ_t = backend.tensor_from_i32(&succ_flat, &TensorShape::new(vec![s, k]))?;
    let preds = backend.take_axis(&pred_cb, &pred_t, 0)?;
    let keys = backend.take_axis(&succ_cb, &succ_t, 0)?;
    let hp3 = backend.reshape(&h_proj, &[7, 1, 256])?;
    let scaled = backend.mul(&preds, &hp3)?;
    let keys_t = backend.transpose(&keys, &[0, 2, 1])?;
    let ref_pair = backend.cast_f32(&backend.matmul(&scaled, &keys_t)?)?;
    let diff = backend.rel_l2_diff(&pair_g, &ref_pair)?;
    assert!(diff < 1e-2, "dflash_select_gpu pair bf16 rel_l2={diff}");
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn metal_logits_tail_pruned_tightens_dense_temp1_topk_exact() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let vocab = 248_320usize;
    let mut dense = vec![-20.0_f32; 2 * vocab];
    for row in 0..2usize {
        for i in 0..20_000usize {
            dense[row * vocab + i] = 5.0 - (i as f32) * 0.0005;
        }
        for rank in 0..20usize {
            dense[row * vocab + 100_000 + rank * 7 + row] = 15.0 - (rank as f32) * 0.1;
        }
    }
    let logits = backend
        .cast_bf16(&backend.tensor_from_f32(&dense, &TensorShape::new(vec![1, 2, vocab]))?)?;
    let rows = backend.logits_tail_pruned(&logits, 14.0, 20)?;
    assert_eq!(rows.len(), 2);
    for (row_idx, row) in rows.iter().enumerate() {
        assert!(
            row.len() >= 20 && row.len() <= 256,
            "row={row_idx} len={}",
            row.len()
        );
        let mut sorted = row.clone();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        assert_eq!(sorted[0].0, (100_000 + row_idx) as u32);
        assert_eq!(sorted[19].0, (100_000 + 19 * 7 + row_idx) as u32);
    }

    // Pathological uniform-zero logits overflow histogram bin 0 and must hit GPU argpartition.
    let zeros = backend.cast_bf16(
        &backend.tensor_from_f32(&vec![0.0_f32; vocab], &TensorShape::new(vec![1, 1, vocab]))?,
    )?;
    let z_rows = backend.logits_tail_pruned(&zeros, 14.0, 20)?;
    assert_eq!(z_rows.len(), 1);
    assert_eq!(z_rows[0].len(), 20);
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn metal_dflash_narrow_vocab_qmv_and_select_remaps_tail_ids() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (v_full, prefix_rows, tail_start, tail_rows) =
        (248_320_usize, 1024_usize, 248_000_usize, 320_usize);
    let v_narrow = prefix_rows + tail_rows;
    let (s, r) = (7_usize, 256_usize);
    let mut logits_v = vec![-12.0_f32; s * v_narrow];
    for row in 0..s {
        // Put highest score in the special-token tail (index prefix_rows + 17 + row -> 248_017 + row)
        logits_v[row * v_narrow + prefix_rows + 17 + row] = 25.0;
        // Second highest in prefix (index 42 + row)
        logits_v[row * v_narrow + 42 + row] = 22.0;
    }
    let logits = backend
        .cast_bf16(&backend.tensor_from_f32(&logits_v, &TensorShape::new(vec![1, s, v_narrow]))?)?;
    let pred_cb = make_tensor(&backend, v_full * r, vec![v_full, r], 401, true)?;
    let succ_cb = make_tensor(&backend, v_full * r, vec![v_full, r], 402, true)?;
    let h_proj = make_tensor(&backend, s * r, vec![s, r], 403, true)?;
    let (ids_g, unary_g, _pair_g) = backend.dflash_select_gpu(
        &logits,
        &h_proj,
        &pred_cb,
        &succ_cb,
        10,
        1.0,
        0.0,
        prefix_rows as i32,
        tail_start as i32,
    )?;
    let got_ids = ids_g.to_vec_i64()?;
    let got_u = unary_g.to_vec_f32()?;
    for row in 0..s {
        assert_eq!(got_ids[row * 16] as usize, tail_start + 17 + row);
        assert_eq!(got_ids[row * 16 + 1] as usize, 42 + row);
        assert!((got_u[row * 16] - 25.0).abs() < 1e-2);
    }

    // Verify op_qmv_small_batch_narrow_vocab matches sliced full quantized_matmul.
    let (k_dim, l) = (512_usize, 4_usize);
    let x = make_tensor(&backend, l * k_dim, vec![1, l, k_dim], 501, true)?;
    let w_full_f = make_tensor(&backend, v_full * k_dim, vec![v_full, k_dim], 502, true)?;
    let q = backend.quantize_affine(&w_full_f, 64, 4)?;
    let narrow_out = backend.qmv_small_batch_narrow_vocab(
        &x,
        &q.weight,
        &q.scales,
        &q.biases,
        64,
        4,
        prefix_rows as i32,
        tail_start as i32,
        tail_rows as i32,
    )?;
    let full_out = backend.quantized_matmul(
        &x,
        &q.weight,
        &q.scales,
        Some(&q.biases),
        QuantArgs {
            group_size: 64,
            bits: 4,
            mode: "affine",
        },
    )?;
    let ref_prefix = backend.slice(&full_out, &[0, 0, 0], &[1, l as i32, prefix_rows as i32])?;
    let ref_tail = backend.slice(
        &full_out,
        &[0, 0, tail_start as i32],
        &[1, l as i32, (tail_start + tail_rows) as i32],
    )?;
    let ref_narrow = backend.concat2(&ref_prefix, &ref_tail, -1)?;
    let diff = backend.rel_l2_diff(&narrow_out, &ref_narrow)?;
    assert!(
        diff < 2e-2,
        "qmv_small_batch_narrow_vocab rel_l2={diff} exceeds 2e-2"
    );
    Ok(())
}

#[test]
fn metal_dflash_qkv_prep_matches_unfused_f16_and_bf16() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let f16_ref = backend.tensor_from_raw_bytes(
        &[0u8; 2],
        &TensorShape::new(vec![1]),
        oxil_backend::RawDType::F16,
    )?;
    let (seq, n_q, n_kv, d) = (8_usize, 16_usize, 2_usize, 128_usize);
    let q_dim = (n_q * d) as i32;
    let kv_dim = (n_kv * d) as i32;
    let total = (n_q + 2 * n_kv) * d;
    let offset = 137_i32;
    let theta = 10_000_000.0_f32;
    let eps = 1e-6_f32;

    for use_bf16 in [false, true] {
        let qkv_f32 = make_tensor(&backend, seq * total, vec![1, seq, total], 701, false)?;
        let qn_f32 = make_tensor(&backend, d, vec![d], 702, false)?;
        let kn_f32 = make_tensor(&backend, d, vec![d], 703, false)?;
        let (qkv, qn, kn) = if use_bf16 {
            (
                backend.cast_bf16(&qkv_f32)?,
                backend.cast_bf16(&qn_f32)?,
                backend.cast_bf16(&kn_f32)?,
            )
        } else {
            (
                backend.cast_like(&qkv_f32, &f16_ref)?,
                backend.cast_like(&qn_f32, &f16_ref)?,
                backend.cast_like(&kn_f32, &f16_ref)?,
            )
        };

        let (q_f, k_f, v_f) = backend.dflash_qkv_prep(
            &qkv,
            &qn,
            &kn,
            n_q as i32,
            n_kv as i32,
            d as i32,
            offset,
            theta,
            eps,
        )?;

        let q_raw = backend.slice(&qkv, &[0, 0, 0], &[1, seq as i32, q_dim])?;
        let k_raw = backend.slice(&qkv, &[0, 0, q_dim], &[1, seq as i32, q_dim + kv_dim])?;
        let v_raw = backend.slice(
            &qkv,
            &[0, 0, q_dim + kv_dim],
            &[1, seq as i32, q_dim + 2 * kv_dim],
        )?;
        let q_r = backend.reshape(&q_raw, &[1, seq as i32, n_q as i32, d as i32])?;
        let k_r = backend.reshape(&k_raw, &[1, seq as i32, n_kv as i32, d as i32])?;
        let v_ref = backend.transpose(
            &backend.reshape(&v_raw, &[1, seq as i32, n_kv as i32, d as i32])?,
            &[0, 2, 1, 3],
        )?;
        let q_n = backend.rms_norm(&q_r, &qn, eps)?;
        let k_n = backend.rms_norm(&k_r, &kn, eps)?;
        let q_ref = backend.rope(
            &backend.transpose(&q_n, &[0, 2, 1, 3])?,
            d as i32,
            theta,
            offset,
        )?;
        let k_ref = backend.rope(
            &backend.transpose(&k_n, &[0, 2, 1, 3])?,
            d as i32,
            theta,
            offset,
        )?;

        let dq = backend.rel_l2_diff(&q_f, &q_ref)?;
        let dk = backend.rel_l2_diff(&k_f, &k_ref)?;
        let dv = backend.rel_l2_diff(&v_f, &v_ref)?;
        let tol = if use_bf16 { 8e-3 } else { 2e-3 };
        assert!(dq < tol, "dflash_qkv_prep Q bf16={use_bf16} rel_l2={dq}");
        assert!(dk < tol, "dflash_qkv_prep K bf16={use_bf16} rel_l2={dk}");
        assert!(dv == 0.0, "dflash_qkv_prep V bf16={use_bf16} rel_l2={dv}");
    }
    Ok(())
}

#[test]
fn metal_dflash_grouped_conv_packed_matches_unfused_with_residual() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let f16_ref = backend.tensor_from_raw_bytes(
        &[0u8; 2],
        &TensorShape::new(vec![1]),
        oxil_backend::RawDType::F16,
    )?;
    let (seq, taps, groups, gs) = (8_usize, 2_usize, 128_usize, 16_usize);
    let h = groups * gs;
    let proj_w = 2 * taps * groups;
    for use_bf16 in [false, true] {
        let x0 = make_tensor(&backend, seq * h, vec![1, seq, h], 801, false)?;
        let r0 = make_tensor(&backend, seq * h, vec![1, seq, h], 802, false)?;
        let p0 = make_tensor(&backend, seq * proj_w, vec![1, seq, proj_w], 803, false)?;
        let b0 = make_tensor(&backend, taps * h, vec![1, taps, groups, gs], 804, false)?;
        let (x, res, proj) = if use_bf16 {
            (
                backend.cast_bf16(&x0)?,
                backend.cast_bf16(&r0)?,
                backend.cast_bf16(&p0)?,
            )
        } else {
            (
                backend.cast_like(&x0, &f16_ref)?,
                backend.cast_like(&r0, &f16_ref)?,
                backend.cast_like(&p0, &f16_ref)?,
            )
        };
        let coeffs = backend.reshape(
            &backend.cast_f32(&proj)?,
            &[seq as i32, 2, taps as i32, groups as i32],
        )?;
        let d0 = backend.squeeze(
            &backend.slice(
                &coeffs,
                &[0, 0, 0, 0],
                &[seq as i32, 1, taps as i32, groups as i32],
            )?,
            1,
        )?;
        let d1 = backend.squeeze(
            &backend.slice(
                &coeffs,
                &[0, 1, 0, 0],
                &[seq as i32, 2, taps as i32, groups as i32],
            )?,
            1,
        )?;
        let ref_s0 =
            backend.dflash_grouped_conv(&x, &d0, &b0, taps as i32, groups as i32, gs as i32)?;
        let fast_s0 = backend.dflash_grouped_conv_packed(
            &x,
            &proj,
            &b0,
            None,
            0,
            taps as i32,
            groups as i32,
            gs as i32,
        )?;
        let diff0 = backend.rel_l2_diff(&fast_s0, &ref_s0)?;
        assert!(diff0 == 0.0, "packed side=0 bf16={use_bf16} diff={diff0}");

        let ref_s1 = backend.add(
            &res,
            &backend.dflash_grouped_conv(&x, &d1, &b0, taps as i32, groups as i32, gs as i32)?,
        )?;
        let fast_s1 = backend.dflash_grouped_conv_packed(
            &x,
            &proj,
            &b0,
            Some(&res),
            1,
            taps as i32,
            groups as i32,
            gs as i32,
        )?;
        let diff1 = backend.rel_l2_diff(&fast_s1, &ref_s1)?;
        assert!(
            diff1 == 0.0,
            "packed side=1+res bf16={use_bf16} diff={diff1}"
        );
    }
    Ok(())
}
