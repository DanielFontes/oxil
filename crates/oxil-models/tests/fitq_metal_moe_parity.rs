#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::type_complexity,
    clippy::too_many_lines
)]

//! Metal GPU parity and 0-ULP `L=8 == L=1` verification for FITQ `MoE` decode and grouped prefill.

use oxil_backend::{
    ComputeBackend, FitqMoeDecodeParams, FitqSwitchProj, MlxBackend, RawDType, Tensor, TensorShape,
    require_metal_backend,
};
use oxil_models::fitq::{TrellisCode, dequantize_oqh_v2_dense_cpu, repack_tile_words};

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

#[test]
fn fitq_moe_decode_and_prefill_homogeneous_and_mixed_zero_ulp_l8()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let mut rng = Rng::new(0xFA11_0006);

    let ne = 14usize;
    let top_k = 4usize;
    let k_dim = 256usize;
    let ni_dim = 128usize;
    let n_dim = 256usize;
    let gu_rot_in = 256usize;
    let gu_rot_out = 128usize;
    let dn_rot_in = 128usize;
    let dn_rot_out = 128usize;

    for &is_mixed in &[false, true] {
        let codes: Vec<TrellisCode> = if is_mixed {
            (0..ne)
                .map(|e| TrellisCode::ALL[e % TrellisCode::ALL.len()])
                .collect()
        } else {
            vec![TrellisCode::T3p5; ne]
        };
        let gu_shared_isign = !is_mixed;
        let shared_gu_is_words = make_sign_words(&mut rng, k_dim);

        let mut gu_dense_all = Vec::with_capacity(ne);
        let mut dn_dense_all = Vec::with_capacity(ne);
        let mut gu_words_slab = Vec::new();
        let mut gu_offsets: Vec<i64> = vec![0];
        let mut gu_rscale_all = Vec::with_capacity(ne * 2 * ni_dim);
        let mut gu_isign_all = Vec::new();
        let mut gu_osign_all = Vec::new();

        let mut dn_words_slab = Vec::new();
        let mut dn_offsets: Vec<i64> = vec![0];
        let mut dn_rscale_all = Vec::with_capacity(ne * n_dim);
        let mut dn_isign_all = Vec::new();
        let mut dn_osign_all = Vec::new();

        for (e, &code) in codes.iter().enumerate() {
            let gu_tiles = (2 * ni_dim / 16) * (k_dim / 16);
            let gu_canon: Vec<u32> = (0..gu_tiles * code.tile_words())
                .map(|_| rng.next_u32())
                .collect();
            let gu_rep = repack_tile_words(&gu_canon, 2 * ni_dim, k_dim, code)?;
            let gu_rs: Vec<f32> = (0..2 * ni_dim)
                .map(|_| 0.01 + 0.02 * (rng.next_f32() * 0.5 + 0.5))
                .collect();
            let gu_is = if gu_shared_isign {
                shared_gu_is_words.clone()
            } else {
                make_sign_words(&mut rng, k_dim)
            };
            let gu_os = make_sign_words(&mut rng, 2 * ni_dim);
            let gu_dense = dequantize_oqh_v2_dense_cpu(
                &gu_rep,
                &gu_rs,
                &gu_is,
                &gu_os,
                code,
                2 * ni_dim,
                k_dim,
                gu_rot_in,
                gu_rot_out,
            )?;
            gu_dense_all.push(gu_dense);
            gu_words_slab.extend_from_slice(&gu_rep);
            gu_offsets.push(i64::try_from(gu_words_slab.len())?);
            gu_rscale_all.extend_from_slice(&gu_rs);
            if !gu_shared_isign || e == 0 {
                gu_isign_all.extend_from_slice(&gu_is);
            }
            gu_osign_all.extend_from_slice(&gu_os);

            let dn_tiles = (n_dim / 16) * (ni_dim / 16);
            let dn_canon: Vec<u32> = (0..dn_tiles * code.tile_words())
                .map(|_| rng.next_u32())
                .collect();
            let dn_rep = repack_tile_words(&dn_canon, n_dim, ni_dim, code)?;
            let dn_rs: Vec<f32> = (0..n_dim)
                .map(|_| 0.01 + 0.02 * (rng.next_f32() * 0.5 + 0.5))
                .collect();
            let dn_is = make_sign_words(&mut rng, ni_dim);
            let dn_os = make_sign_words(&mut rng, n_dim);
            let dn_dense = dequantize_oqh_v2_dense_cpu(
                &dn_rep, &dn_rs, &dn_is, &dn_os, code, n_dim, ni_dim, dn_rot_in, dn_rot_out,
            )?;
            dn_dense_all.push(dn_dense);
            dn_words_slab.extend_from_slice(&dn_rep);
            dn_offsets.push(i64::try_from(dn_words_slab.len())?);
            dn_rscale_all.extend_from_slice(&dn_rs);
            dn_isign_all.extend_from_slice(&dn_is);
            dn_osign_all.extend_from_slice(&dn_os);
        }

        let gu_w_gpu = if is_mixed {
            tensor_u32(&backend, &gu_words_slab, vec![gu_words_slab.len()])?
        } else {
            tensor_u32(
                &backend,
                &gu_words_slab,
                vec![ne, 2 * ni_dim, k_dim * codes[0].tile_words() / 256],
            )?
        };
        let dn_w_gpu = if is_mixed {
            tensor_u32(&backend, &dn_words_slab, vec![dn_words_slab.len()])?
        } else {
            tensor_u32(
                &backend,
                &dn_words_slab,
                vec![ne, n_dim, ni_dim * codes[0].tile_words() / 256],
            )?
        };
        let gu_rs_gpu =
            backend.tensor_from_f32(&gu_rscale_all, &TensorShape::new(vec![ne, 2 * ni_dim]))?;
        let dn_rs_gpu =
            backend.tensor_from_f32(&dn_rscale_all, &TensorShape::new(vec![ne, n_dim]))?;
        let gu_is_gpu = if gu_shared_isign {
            tensor_u32(&backend, &gu_isign_all, vec![1, k_dim / 32])?
        } else {
            tensor_u32(&backend, &gu_isign_all, vec![ne, 1, k_dim / 32])?
        };
        let gu_os_gpu = tensor_u32(&backend, &gu_osign_all, vec![ne, 2 * ni_dim / 128, 4])?;
        let dn_is_gpu = tensor_u32(&backend, &dn_isign_all, vec![ne, 1, ni_dim / 32])?;
        let dn_os_gpu = tensor_u32(&backend, &dn_osign_all, vec![ne, n_dim / 128, 4])?;

        let code_u8: Vec<u8> = codes
            .iter()
            .map(|c| u8::try_from(c.code_id()).unwrap_or(0))
            .collect();
        let ec_gpu = tensor_u8(&backend, &code_u8, vec![ne])?;
        let gu_off_gpu = backend.tensor_from_i64(&gu_offsets, &TensorShape::new(vec![ne + 1]))?;
        let dn_off_gpu = backend.tensor_from_i64(&dn_offsets, &TensorShape::new(vec![ne + 1]))?;

        let seq_len = 8usize;
        let x_data: Vec<f32> = (0..seq_len * k_dim).map(|_| rng.next_f32()).collect();
        let mut r_logits = vec![0.0_f32; seq_len * ne];
        for l in 0..seq_len {
            for e in 0..ne {
                r_logits[l * ne + e] = rng.next_f32() * 0.5
                    + if e == (l % 3) || e == ((l + 1) % 3) {
                        3.0
                    } else {
                        0.0
                    };
            }
        }
        let sh_out: Vec<f32> = (0..seq_len * n_dim).map(|_| rng.next_f32() * 0.5).collect();
        let sh_gate: Vec<f32> = (0..seq_len).map(|_| rng.next_f32()).collect();

        let mut cpu_out = vec![0.0_f32; seq_len * n_dim];
        for l in 0..seq_len {
            let row = &r_logits[l * ne..(l + 1) * ne];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f64> = row.iter().map(|&v| f64::from(v - max_v).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let mut probs: Vec<(usize, f64)> = exps
                .iter()
                .enumerate()
                .map(|(e, &v)| (e, v / sum_e))
                .collect();
            probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = &probs[..top_k];
            let top_sum: f64 = top.iter().map(|t| t.1).sum();

            let mut acc = vec![0.0_f64; n_dim];
            for &(e, p) in top {
                let w_score = p / top_sum;
                let gu = matmul_ref_f64(
                    &x_data[l * k_dim..(l + 1) * k_dim],
                    &gu_dense_all[e],
                    1,
                    2 * ni_dim,
                    k_dim,
                );
                let mut act = vec![0.0_f32; ni_dim];
                for i in 0..ni_dim {
                    let g = f64::from(gu[i]);
                    let sig = 1.0 / (1.0 + (-g).exp());
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        act[i] = (g * sig * f64::from(gu[ni_dim + i])) as f32;
                    }
                }
                let dn = matmul_ref_f64(&act, &dn_dense_all[e], 1, n_dim, ni_dim);
                for h in 0..n_dim {
                    acc[h] += w_score * f64::from(dn[h]);
                }
            }
            let sg = 1.0 / (1.0 + (-f64::from(sh_gate[l])).exp());
            for h in 0..n_dim {
                #[allow(clippy::cast_possible_truncation)]
                {
                    cpu_out[l * n_dim + h] =
                        (acc[h] + sg * f64::from(sh_out[l * n_dim + h])) as f32;
                }
            }
        }

        let gu_proj = FitqSwitchProj {
            words: &gu_w_gpu,
            rscale: &gu_rs_gpu,
            isign: Some(&gu_is_gpu),
            osign: Some(&gu_os_gpu),
            out_features: 2 * ni_dim,
            in_features: k_dim,
            rot_in: i32::try_from(gu_rot_in)?,
            rot_out: i32::try_from(gu_rot_out)?,
            shared_isign: gu_shared_isign,
            code_id: codes[0].code_id(),
            mixed: is_mixed.then_some((&ec_gpu, &gu_off_gpu)),
        };
        let dn_proj = FitqSwitchProj {
            words: &dn_w_gpu,
            rscale: &dn_rs_gpu,
            isign: Some(&dn_is_gpu),
            osign: Some(&dn_os_gpu),
            out_features: n_dim,
            in_features: ni_dim,
            rot_in: i32::try_from(dn_rot_in)?,
            rot_out: i32::try_from(dn_rot_out)?,
            shared_isign: false,
            code_id: codes[0].code_id(),
            mixed: is_mixed.then_some((&ec_gpu, &dn_off_gpu)),
        };

        let x_gpu = backend.tensor_from_f32(&x_data, &TensorShape::new(vec![1, seq_len, k_dim]))?;
        let rl_gpu = backend.tensor_from_f32(&r_logits, &TensorShape::new(vec![1, seq_len, ne]))?;
        let sh_gpu =
            backend.tensor_from_f32(&sh_out, &TensorShape::new(vec![1, seq_len, n_dim]))?;
        let sg_gpu = backend.tensor_from_f32(&sh_gate, &TensorShape::new(vec![1, seq_len, 1]))?;

        let y8_f32 = backend
            .fitq_trellis_moe_routed_decode(
                &x_gpu,
                &FitqMoeDecodeParams {
                    num_experts: ne,
                    top_k,
                    norm_topk_prob: true,
                    router_logits: &rl_gpu,
                    shared_out: &sh_gpu,
                    shared_gate_logit: &sg_gpu,
                    gate_up: FitqSwitchProj { ..gu_proj },
                    down: FitqSwitchProj { ..dn_proj },
                },
            )?
            .to_vec_f32()?;
        let err_moe = rel_l2(&y8_f32, &cpu_out);
        assert!(
            err_moe < 2.5e-3,
            "is_mixed={is_mixed}: MoE decode L=8 rel_l2={err_moe}"
        );

        let x_bf = backend.cast_bf16(&x_gpu)?;
        let rl_bf = backend.cast_bf16(&rl_gpu)?;
        let sh_bf = backend.cast_bf16(&sh_gpu)?;
        let sg_bf = backend.cast_bf16(&sg_gpu)?;
        let y8_bf = backend
            .fitq_trellis_moe_routed_decode(
                &x_bf,
                &FitqMoeDecodeParams {
                    num_experts: ne,
                    top_k,
                    norm_topk_prob: true,
                    router_logits: &rl_bf,
                    shared_out: &sh_bf,
                    shared_gate_logit: &sg_bf,
                    gate_up: FitqSwitchProj { ..gu_proj },
                    down: FitqSwitchProj { ..dn_proj },
                },
            )?
            .to_vec_f32()?;

        for l in 0..seq_len {
            let l_i = i32::try_from(l)?;
            let x1 = backend.slice(&x_bf, &[0, l_i, 0], &[1, l_i + 1, i32::try_from(k_dim)?])?;
            let rl1 = backend.slice(&rl_bf, &[0, l_i, 0], &[1, l_i + 1, i32::try_from(ne)?])?;
            let sh1 = backend.slice(&sh_bf, &[0, l_i, 0], &[1, l_i + 1, i32::try_from(n_dim)?])?;
            let sg1 = backend.slice(&sg_bf, &[0, l_i, 0], &[1, l_i + 1, 1])?;
            let y1 = backend
                .fitq_trellis_moe_routed_decode(
                    &x1,
                    &FitqMoeDecodeParams {
                        num_experts: ne,
                        top_k,
                        norm_topk_prob: true,
                        router_logits: &rl1,
                        shared_out: &sh1,
                        shared_gate_logit: &sg1,
                        gate_up: FitqSwitchProj { ..gu_proj },
                        down: FitqSwitchProj { ..dn_proj },
                    },
                )?
                .to_vec_f32()?;
            for h in 0..n_dim {
                assert_eq!(
                    y8_bf[l * n_dim + h].to_bits(),
                    y1[h].to_bits(),
                    "is_mixed={is_mixed} tok={l} h={h}: MoE L=8 vs L=1 ULP mismatch!"
                );
            }
        }

        let m_tot = 71usize;
        let mut sorted_idx: Vec<i32> = (0..m_tot)
            .map(|i| i32::try_from((i * ne) / m_tot).unwrap_or(0))
            .collect();
        sorted_idx.sort_unstable();
        let sx_data: Vec<f32> = (0..m_tot * k_dim).map(|_| rng.next_f32()).collect();
        let mut cpu_pre = Vec::with_capacity(m_tot * 2 * ni_dim);
        for m in 0..m_tot {
            let e = usize::try_from(sorted_idx[m])?;
            cpu_pre.extend_from_slice(&matmul_ref_f64(
                &sx_data[m * k_dim..(m + 1) * k_dim],
                &gu_dense_all[e],
                1,
                2 * ni_dim,
                k_dim,
            ));
        }
        let sx_gpu = backend.tensor_from_f32(&sx_data, &TensorShape::new(vec![m_tot, k_dim]))?;
        let si_gpu = backend.tensor_from_i32(&sorted_idx, &TensorShape::new(vec![m_tot]))?;
        let pre_gpu = backend
            .fitq_trellis_moe_prefill(&sx_gpu, &si_gpu, ne, &gu_proj)?
            .to_vec_f32()?;
        let err_pre = rel_l2(&pre_gpu, &cpu_pre);
        assert!(
            err_pre < 2.5e-3,
            "is_mixed={is_mixed}: MoE prefill GEMM rel_l2={err_pre}"
        );
    }
    Ok(())
}

#[test]
fn fitq_moe_validates_mixed_bounds_and_handles_single_expert_router()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    let mut rng = Rng::new(0xFA11_0007);
    let k_dim = 64usize;
    let ni_dim = 32usize;
    let n_dim = 64usize;
    let code = TrellisCode::T4;

    let gu_w = tensor_u32(
        &backend,
        &vec![0u32; (2 * ni_dim / 16) * (k_dim / 16) * code.tile_words()],
        vec![1, 2 * ni_dim, k_dim * code.tile_words() / 256],
    )?;
    let dn_w = tensor_u32(
        &backend,
        &vec![0u32; (n_dim / 16) * (ni_dim / 16) * code.tile_words()],
        vec![1, n_dim, ni_dim * code.tile_words() / 256],
    )?;
    let gu_rs = backend.tensor_from_f32(
        &vec![0.01f32; 2 * ni_dim],
        &TensorShape::new(vec![1, 2 * ni_dim]),
    )?;
    let dn_rs =
        backend.tensor_from_f32(&vec![0.01f32; n_dim], &TensorShape::new(vec![1, n_dim]))?;
    let x1 = backend.tensor_from_f32(&vec![0.1f32; k_dim], &TensorShape::new(vec![1, 1, k_dim]))?;
    // L=1, NE=1 router_logits -> 1-element tensor (Metal `constant` address space check!).
    let rl1 = backend.tensor_from_f32(&[0.5f32], &TensorShape::new(vec![1, 1, 1]))?;
    let sh1 =
        backend.tensor_from_f32(&vec![0.25f32; n_dim], &TensorShape::new(vec![1, 1, n_dim]))?;
    let sg1 = backend.tensor_from_f32(&[0.0f32], &TensorShape::new(vec![1, 1, 1]))?;

    let gu_proj = FitqSwitchProj {
        words: &gu_w,
        rscale: &gu_rs,
        isign: None,
        osign: None,
        out_features: 2 * ni_dim,
        in_features: k_dim,
        rot_in: 1,
        rot_out: 1,
        shared_isign: true,
        code_id: code.code_id(),
        mixed: None,
    };
    let dn_proj = FitqSwitchProj {
        words: &dn_w,
        rscale: &dn_rs,
        isign: None,
        osign: None,
        out_features: n_dim,
        in_features: ni_dim,
        rot_in: 1,
        rot_out: 1,
        shared_isign: true,
        code_id: code.code_id(),
        mixed: None,
    };
    let y = backend
        .fitq_trellis_moe_routed_decode(
            &x1,
            &FitqMoeDecodeParams {
                num_experts: 1,
                top_k: 1,
                norm_topk_prob: true,
                router_logits: &rl1,
                shared_out: &sh1,
                shared_gate_logit: &sg1,
                gate_up: FitqSwitchProj { ..gu_proj },
                down: FitqSwitchProj { ..dn_proj },
            },
        )?
        .to_vec_f32()?;
    assert_eq!(y.len(), n_dim);
    assert!(y.iter().all(|v| v.is_finite()));

    // Invalid mixed expert code (99) and negative/OOB offset must be rejected by C++.
    let _ = rng.next_u32();
    let bad_ec = tensor_u8(&backend, &[99u8], vec![1])?;
    let bad_off = backend.tensor_from_i64(&[0, 0], &TensorShape::new(vec![2]))?;
    let flat_w = tensor_u32(&backend, &vec![0u32; 256], vec![256])?;
    let bad_gu = FitqSwitchProj {
        words: &flat_w,
        mixed: Some((&bad_ec, &bad_off)),
        ..gu_proj
    };
    assert!(
        backend
            .fitq_trellis_moe_routed_decode(
                &x1,
                &FitqMoeDecodeParams {
                    num_experts: 1,
                    top_k: 1,
                    norm_topk_prob: true,
                    router_logits: &rl1,
                    shared_out: &sh1,
                    shared_gate_logit: &sg1,
                    gate_up: bad_gu,
                    down: FitqSwitchProj { ..dn_proj },
                },
            )
            .is_err()
    );
    Ok(())
}
