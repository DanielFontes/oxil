//! Integration tests for QTIP Block-16 LDLQ Hessian-guided FITQ encoding.

use oxil_models::fitq::{
    CpuTrellisBackend, EncodedPackedMatrix, FitqEffort, TrellisCode, compute_block16_ldlt,
    decode_tile, encode_batch_packed_ldlq, encode_packed_matrix, eval_hessian_sqnr_db,
    generate_signs, rotate_f64_to_f32, rotate_hessian_in,
};

#[test]
#[allow(clippy::cast_precision_loss, clippy::expect_used)]
fn block16_ldlq_beats_unweighted_fitq_on_correlated_hessian() {
    let dim = 64usize;
    let rows = 64usize;
    let mut h = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        let scale_i = if i < 16 { 8.0 } else { 1.0 };
        for j in 0..dim {
            let scale_j = if j < 16 { 8.0 } else { 1.0 };
            let corr = 0.65_f64.powi(i32::try_from(i.abs_diff(j)).unwrap_or(i32::MAX));
            h[i * dim + j] = scale_i * scale_j * corr;
        }
        h[i * dim + i] += 0.5;
    }
    let (sin_f, _) = generate_signs(dim, 777, "ldlq.in").expect("sin");
    let (sout_f, _) = generate_signs(rows, 777, "ldlq.out").expect("sout");
    let h_rot = rotate_hessian_in(&h, dim, 64, &sin_f).expect("rot H");
    let plan = compute_block16_ldlt(&h_rot, dim, 0.01).expect("ldlt");
    assert_eq!(plan.n_blocks, dim / 16);
    assert!(plan.diag_ratio >= 1.0);

    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let weights: Vec<f32> = (0..rows * dim)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.2
        })
        .collect();
    let backend = CpuTrellisBackend { max_threads: 2 };
    let base_enc = encode_packed_matrix(
        &weights,
        rows,
        dim,
        TrellisCode::T2,
        64,
        64,
        Some(&sin_f),
        Some(&sout_f),
        FitqEffort::Fast,
        &backend,
    )
    .expect("base enc");
    let ldlq_enc = encode_batch_packed_ldlq(
        &[weights.as_slice()],
        rows,
        dim,
        TrellisCode::T2,
        64,
        64,
        &sin_f,
        &[sout_f.as_slice()],
        &plan,
        FitqEffort::Fast,
        &backend,
        true,
    )
    .expect("ldlq enc")
    .pop()
    .expect("one");

    let w_rot =
        rotate_f64_to_f32(&weights, rows, dim, Some(&sin_f), 64, Some(&sout_f), 64).expect("r");
    let deq_rot = |enc: &EncodedPackedMatrix| -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * dim];
        let mut tb = [0u8; 256];
        let wt = TrellisCode::T2.tile_words();
        for tr in 0..rows / 16 {
            for tc in 0..dim / 16 {
                let tidx = tr * (dim / 16) + tc;
                decode_tile(
                    &enc.streams[tidx * wt..(tidx + 1) * wt],
                    TrellisCode::T2,
                    &mut tb,
                )
                .expect("dec");
                for lr in 0..16 {
                    let r = tr * 16 + lr;
                    let sc = enc.s_row_f32[r] * enc.unit;
                    for lc in 0..16 {
                        out[r * dim + tc * 16 + lc] =
                            (f32::from(tb[lr * 16 + lc]) - TrellisCode::T2.centre()) * sc;
                    }
                }
            }
        }
        out
    };
    let sqnr_base = eval_hessian_sqnr_db(&w_rot, &deq_rot(&base_enc), &h_rot, rows, dim);
    let sqnr_ldlq = eval_hessian_sqnr_db(&w_rot, &deq_rot(&ldlq_enc), &h_rot, rows, dim);
    assert!(
        sqnr_ldlq > sqnr_base + 0.3,
        "expected Block-16 LDLQ ({sqnr_ldlq:.2} dB) to beat unweighted FITQ ({sqnr_base:.2} dB)"
    );
}
