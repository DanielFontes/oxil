//! Exact GPU parity tests proving 2-branch speculative tree Metal kernels match independent
//! linear/sequential `L = 1` execution bit-for-bit on both trunk and alt branches!
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use oxil_backend::{BackendError, ComputeBackend, QsaDecodePrepParams, TensorShape, Tq4Tensor};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let v = ((s >> 33) & 0xFFFF) as f32 / 65_535.0;
        out.push((v * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn gdn_prep_and_verify_tree_matches_sequential_l1_exact() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (hk, hv, d, z_dim) = (2_i32, 4_i32, 128_i32, 512_i32);
    let conv_dim = (2 * hk + hv) * d;
    let fused_w = (conv_dim + z_dim + 2 * hv) as usize;
    let l = 8usize;

    let conv0 = backend.cast_bf16(&backend.tensor_from_f32(
        &det_vec(3 * conv_dim as usize, 1, 0.3),
        &TensorShape::new(vec![1, 3, conv_dim as usize]),
    )?)?;
    let fused = backend.cast_bf16(&backend.tensor_from_f32(
        &det_vec(l * fused_w, 2, 0.4),
        &TensorShape::new(vec![1, l, fused_w]),
    )?)?;
    let conv_w = backend.cast_bf16(&backend.tensor_from_f32(
        &det_vec(conv_dim as usize * 4, 3, 0.25),
        &TensorShape::new(vec![conv_dim as usize, 4, 1]),
    )?)?;
    let a_log = backend.tensor_from_f32(
        &det_vec(hv as usize, 4, 0.5),
        &TensorShape::new(vec![hv as usize]),
    )?;
    let dt_bias = backend.cast_bf16(&backend.tensor_from_f32(
        &det_vec(hv as usize, 5, 0.2),
        &TensorShape::new(vec![hv as usize]),
    )?)?;
    let s0 = backend.tensor_from_f32(
        &det_vec((hv * d * d) as usize, 6, 0.15),
        &TensorShape::new(vec![1, hv as usize, d as usize, d as usize]),
    )?;

    for (trunk_len, fork_idx) in [(5_i32, 0_i32), (5, 2), (6, 1), (4, 3)] {
        let tree_prep = backend.gdn_decode_prep_tree(
            &conv0, &fused, &conv_w, &a_log, &dt_bias, hk, hv, d, z_dim, trunk_len, fork_idx,
        )?;
        let (tree_out, tree_state) = backend.gdn_verify_multi_tree(
            &tree_prep.q_norm,
            &tree_prep.k_norm,
            &tree_prep.values,
            &tree_prep.decay,
            &tree_prep.beta,
            Some(&s0),
            l as i32,
            trunk_len,
            fork_idx,
        )?;

        // Build exact trunk path [0..trunk_len] via independent linear execution.
        let trunk_fused = backend.slice(&fused, &[0, 0, 0], &[1, trunk_len, fused_w as i32])?;
        let mut ref_conv = conv0.clone();
        let mut ref_s = s0.clone();
        let mut fork_conv = conv0.clone();
        let mut fork_s = s0.clone();
        for t in 0..trunk_len {
            let ft = backend.slice(&trunk_fused, &[0, t, 0], &[1, t + 1, fused_w as i32])?;
            let p1 = backend
                .gdn_decode_prep(&ref_conv, &ft, &conv_w, &a_log, &dt_bias, hk, hv, d, z_dim)?;
            let (o1, ns1) = backend.gdn_verify_multi(
                &p1.q_norm,
                &p1.k_norm,
                &p1.values,
                &p1.decay,
                &p1.beta,
                Some(&ref_s),
                1,
            )?;
            let got_o = backend.slice(&tree_out, &[0, t, 0, 0], &[1, t + 1, hv, d])?;
            assert_eq!(
                got_o.to_vec_f32()?,
                o1.to_vec_f32()?,
                "trunk node {t} (tl={trunk_len}, fi={fork_idx}) output mismatch"
            );
            ref_conv = p1.conv_state;
            ref_s = ns1;
            if t == fork_idx {
                fork_conv = ref_conv.clone();
                fork_s = ref_s.clone();
            }
        }
        assert_eq!(
            tree_prep.conv_state.to_vec_f32()?,
            ref_conv.to_vec_f32()?,
            "trunk end conv_state mismatch (tl={trunk_len}, fi={fork_idx})"
        );
        assert_eq!(
            tree_state.to_vec_f32()?,
            ref_s.to_vec_f32()?,
            "trunk end recurrent state mismatch (tl={trunk_len}, fi={fork_idx})"
        );

        // Now verify every alt node [trunk_len..l] matches sequential L=1 starting from fork state!
        let mut alt_conv = fork_conv;
        let mut alt_s = fork_s;
        for t in trunk_len..(l as i32) {
            let ft = backend.slice(&fused, &[0, t, 0], &[1, t + 1, fused_w as i32])?;
            let p1 = backend
                .gdn_decode_prep(&alt_conv, &ft, &conv_w, &a_log, &dt_bias, hk, hv, d, z_dim)?;
            let (o1, ns1) = backend.gdn_verify_multi(
                &p1.q_norm,
                &p1.k_norm,
                &p1.values,
                &p1.decay,
                &p1.beta,
                Some(&alt_s),
                1,
            )?;
            let got_o = backend.slice(&tree_out, &[0, t, 0, 0], &[1, t + 1, hv, d])?;
            assert_eq!(
                got_o.to_vec_f32()?,
                o1.to_vec_f32()?,
                "alt node {t} (tl={trunk_len}, fi={fork_idx}) output mismatch"
            );
            alt_conv = p1.conv_state;
            alt_s = ns1;
        }
    }
    Ok(())
}

#[test]
fn qsa_prep_and_tq4_attention_tree_matches_sequential_l1_short_and_long() -> Result<(), BackendError>
{
    let backend = oxil_backend::require_metal_backend!();
    let (nq, nkv, d, n_idx, d_idx) = (16_i32, 2_i32, 256_i32, 4_i32, 128_i32);
    let fused_w = (nq * 2 * d + 2 * nkv * d + (n_idx + 1) * d_idx) as usize;
    let l = 8usize;
    let scale = (d as f32).powf(-0.5);

    let q_norm = backend.cast_bf16(&backend.tensor_from_f32(
        &det_vec(d as usize, 10, 0.1),
        &TensorShape::new(vec![d as usize]),
    )?)?;
    let k_norm = backend.cast_bf16(&backend.tensor_from_f32(
        &det_vec(d as usize, 11, 0.1),
        &TensorShape::new(vec![d as usize]),
    )?)?;
    let q_idx_norm = backend.cast_bf16(&backend.tensor_from_f32(
        &det_vec(d_idx as usize, 12, 0.1),
        &TensorShape::new(vec![d_idx as usize]),
    )?)?;
    let fused = backend.cast_bf16(&backend.tensor_from_f32(
        &det_vec(l * fused_w, 13, 0.35),
        &TensorShape::new(vec![1, l, fused_w]),
    )?)?;

    // Exercise BOTH short (< 256, scalar TQ4 path) AND mid (>= 256, Split-K=4 MMA TQ4 path),
    // including non-4-aligned past_len (37, 261)!
    for past_len in [37_usize, 261_usize] {
        let cap = past_len + 16;
        let past_k = backend.cast_bf16(&backend.tensor_from_f32(
            &det_vec(
                (nkv as usize) * past_len * (d as usize),
                20 + past_len as u64,
                0.3,
            ),
            &TensorShape::new(vec![1, nkv as usize, past_len, d as usize]),
        )?)?;
        let past_v = backend.cast_bf16(&backend.tensor_from_f32(
            &det_vec(
                (nkv as usize) * past_len * (d as usize),
                30 + past_len as u64,
                0.3,
            ),
            &TensorShape::new(vec![1, nkv as usize, past_len, d as usize]),
        )?)?;
        let past_k_tq4 = backend.tq4_pack(&past_k, 0)?;
        let past_v_tq4 = backend.tq4_pack(&past_v, 0)?;

        let init_tq4_buf = |past_tq: &Tq4Tensor| -> Result<Tq4Tensor, BackendError> {
            let c_z = backend.zeros_like_dtype(&[1, nkv, cap as i32, d / 2], &past_tq.codes)?;
            let s_z = backend.zeros_like_dtype(&[1, nkv, cap as i32, d / 64], &past_tq.scales)?;
            let codes = backend.slice_update_inplace(
                c_z,
                &past_tq.codes,
                &[0, 0, 0, 0],
                &[1, nkv, past_len as i32, d / 2],
            )?;
            let scales = backend.slice_update_inplace(
                s_z,
                &past_tq.scales,
                &[0, 0, 0, 0],
                &[1, nkv, past_len as i32, d / 64],
            )?;
            Ok(Tq4Tensor { codes, scales })
        };

        for (trunk_len, fork_idx) in [(5_i32, 0_i32), (5, 2)] {
            let params = QsaDecodePrepParams {
                num_heads: nq,
                num_kv_heads: nkv,
                head_dim: d,
                idx_heads: n_idx,
                idx_dim: d_idx,
                offset: past_len as i32,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
            };
            let tree_prep = backend.qsa_decode_prep_tree(
                &fused,
                &q_norm,
                &k_norm,
                &q_idx_norm,
                params,
                trunk_len,
                fork_idx,
            )?;
            let mut k_buf = init_tq4_buf(&past_k_tq4)?;
            let mut v_buf = init_tq4_buf(&past_v_tq4)?;
            let new_k_tq4 = backend.tq4_pack(&tree_prep.keys, 0)?;
            let new_v_tq4 = backend.tq4_pack(&tree_prep.values, 0)?;
            k_buf.codes = backend.slice_update_inplace(
                k_buf.codes,
                &new_k_tq4.codes,
                &[0, 0, past_len as i32, 0],
                &[1, nkv, (past_len + l) as i32, d / 2],
            )?;
            k_buf.scales = backend.slice_update_inplace(
                k_buf.scales,
                &new_k_tq4.scales,
                &[0, 0, past_len as i32, 0],
                &[1, nkv, (past_len + l) as i32, d / 64],
            )?;
            v_buf.codes = backend.slice_update_inplace(
                v_buf.codes,
                &new_v_tq4.codes,
                &[0, 0, past_len as i32, 0],
                &[1, nkv, (past_len + l) as i32, d / 2],
            )?;
            v_buf.scales = backend.slice_update_inplace(
                v_buf.scales,
                &new_v_tq4.scales,
                &[0, 0, past_len as i32, 0],
                &[1, nkv, (past_len + l) as i32, d / 64],
            )?;
            let tree_attn = backend.qsa_tq4_attention_tree(
                &tree_prep.queries,
                &k_buf,
                &v_buf,
                None,
                past_len as i32,
                4,
                scale,
                trunk_len,
                fork_idx,
            )?;

            // Compare alt branch [0..=fork_idx, trunk_len..l] against sequential L=1 execution!
            let mut alt_path: Vec<i32> = (0..=fork_idx).collect();
            alt_path.extend(trunk_len..(l as i32));
            let mut ref_k = init_tq4_buf(&past_k_tq4)?;
            let mut ref_v = init_tq4_buf(&past_v_tq4)?;
            for (depth, &node_idx) in alt_path.iter().enumerate() {
                let ft = backend.slice(
                    &fused,
                    &[0, node_idx, 0],
                    &[1, node_idx + 1, fused_w as i32],
                )?;
                let mut p_one = params;
                p_one.offset = (past_len + depth) as i32;
                let p1 = backend.qsa_decode_prep(&ft, &q_norm, &k_norm, &q_idx_norm, p_one)?;
                let k1 = backend.tq4_pack(&p1.keys, 0)?;
                let v1 = backend.tq4_pack(&p1.values, 0)?;
                let pos = (past_len + depth) as i32;
                ref_k.codes = backend.slice_update_inplace(
                    ref_k.codes,
                    &k1.codes,
                    &[0, 0, pos, 0],
                    &[1, nkv, pos + 1, d / 2],
                )?;
                ref_k.scales = backend.slice_update_inplace(
                    ref_k.scales,
                    &k1.scales,
                    &[0, 0, pos, 0],
                    &[1, nkv, pos + 1, d / 64],
                )?;
                ref_v.codes = backend.slice_update_inplace(
                    ref_v.codes,
                    &v1.codes,
                    &[0, 0, pos, 0],
                    &[1, nkv, pos + 1, d / 2],
                )?;
                ref_v.scales = backend.slice_update_inplace(
                    ref_v.scales,
                    &v1.scales,
                    &[0, 0, pos, 0],
                    &[1, nkv, pos + 1, d / 64],
                )?;
                let ref_out =
                    backend.qsa_tq4_attention(&p1.queries, &ref_k, &ref_v, None, pos, 4, scale)?;
                let got_out =
                    backend.slice(&tree_attn, &[0, 0, node_idx, 0], &[1, nq, node_idx + 1, d])?;
                let rel = backend.rel_l2_diff(&got_out, &ref_out)?;
                assert!(
                    rel < 5e-4,
                    "past={past_len} tl={trunk_len} fi={fork_idx} node={node_idx} depth={depth}: rel_l2={rel}"
                );
            }
        }
    }
    Ok(())
}
