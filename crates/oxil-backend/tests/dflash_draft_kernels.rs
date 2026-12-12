//! GPU numerical equivalence tests for `DFlash2` draft-side custom Metal kernels.

use oxil_backend::{BackendError, ComputeBackend, MlxBackend, Tensor, TensorShape};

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
        backend.dflash_select_gpu(&logits, &h_proj, &pred_cb, &succ_cb, anchor, 1.0, 0.0)?;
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
